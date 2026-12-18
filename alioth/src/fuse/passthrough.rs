// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A FUSE server that passes requests through to a directory on the host.
//!
//! Every path is resolved from the shared directory one component at a time
//! with `O_NOFOLLOW`, and every operation works on the parent directory's
//! file descriptor (`openat`, `mkdirat`, `fstatat`, ...): a symbolic link,
//! whether the guest made it or swapped it in for a directory after a
//! lookup, is never followed on the host, so the guest cannot reach outside
//! the shared directory. Symbolic links are still served as links, for the
//! guest kernel to resolve inside the guest.
//!
//! The guest is Linux. Its open flags are Linux's, translated here to the
//! host's, and errors go back as Linux error numbers ([`crate::fuse::Error::error_code`]).

use std::collections::HashMap;
use std::ffi::{CStr, CString, OsStr};
use std::fmt::Debug;
use std::fs::File;
use std::io::{self, IoSlice, IoSliceMut, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

use zerocopy::{FromBytes, IntoBytes};

use crate::align_up_ty;
use crate::fuse::bindings::{
    FUSE_KERNEL_MINOR_VERSION, FUSE_KERNEL_VERSION, FUSE_ROOT_ID, FuseAttr, FuseAttrOut,
    FuseBatchForgetIn, FuseCreateIn, FuseCreateOut, FuseDirent, FuseDirentType, FuseEntryOut,
    FuseFlushIn, FuseForgetIn, FuseForgetOne, FuseFsyncIn, FuseGetattrFlag, FuseGetattrIn,
    FuseInHeader, FuseInitIn, FuseInitOut, FuseKstatfs, FuseLinkIn, FuseMkdirIn, FuseOpcode,
    FuseOpenIn, FuseOpenOut, FuseReadIn, FuseReleaseIn, FuseRemovemappingIn, FuseRemovemappingOne,
    FuseRename2In, FuseRenameIn, FuseSetattrIn, FuseSetupmappingFlag, FuseSetupmappingIn,
    FuseStatfsOut, FuseSyncfsIn, FuseWriteIn, FuseWriteOut, RenameFlag,
};
use crate::fuse::{DaxRegion, Fuse, Result, error};

const MAX_BUFFER_SIZE: u32 = 1 << 20;

/// How long the guest may cache entries and attributes, in seconds: changes
/// made on the host, or by another guest sharing the directory, show within
/// this time.
const CACHE_TTL: u64 = 1;

/// Linux's open flags (asm-generic; the same on x86_64 and arm64), which the
/// guest sends. On a Linux host they equal the host's.
pub mod linux_o {
    pub const ACCMODE: u32 = 0o3;
    pub const RDONLY: u32 = 0;
    pub const WRONLY: u32 = 1;
    pub const RDWR: u32 = 2;
    pub const CREAT: u32 = 0o100;
    pub const EXCL: u32 = 0o200;
    pub const TRUNC: u32 = 0o1000;
    pub const APPEND: u32 = 0o2000;
    pub const DSYNC: u32 = 0o10000;
    pub const SYNC: u32 = 0o4010000;
}

/// FATTR_* bits of `FuseSetattrIn::valid`.
mod fattr {
    pub const MODE: u32 = 1 << 0;
    pub const UID: u32 = 1 << 1;
    pub const GID: u32 = 1 << 2;
    pub const SIZE: u32 = 1 << 3;
    pub const ATIME: u32 = 1 << 4;
    pub const MTIME: u32 = 1 << 5;
    pub const FH: u32 = 1 << 6;
    pub const ATIME_NOW: u32 = 1 << 7;
    pub const MTIME_NOW: u32 = 1 << 8;
}

/// The host's open flags for a guest's (Linux) open flags. Only what a file
/// server should act on is kept; `O_NOFOLLOW` and `O_CLOEXEC` are always
/// added.
fn host_o_flags(flags: u32) -> Result<i32> {
    let mut host = match flags & linux_o::ACCMODE {
        0 => libc::O_RDONLY,
        1 => libc::O_WRONLY,
        2 => libc::O_RDWR,
        mode => return error::InvalidAccMode { mode: mode as i32 }.fail(),
    };
    for (linux, h) in [
        (linux_o::CREAT, libc::O_CREAT),
        (linux_o::EXCL, libc::O_EXCL),
        (linux_o::TRUNC, libc::O_TRUNC),
        (linux_o::APPEND, libc::O_APPEND),
    ] {
        if flags & linux == linux {
            host |= h;
        }
    }
    if flags & linux_o::SYNC == linux_o::SYNC {
        host |= libc::O_SYNC;
    } else if flags & linux_o::DSYNC == linux_o::DSYNC {
        host |= libc::O_DSYNC;
    }
    Ok(host | libc::O_NOFOLLOW | libc::O_CLOEXEC)
}

/// Returns the name of a directory entry in a FUSE request.
///
/// The name must be a single path component. Otherwise, e.g. `/etc/passwd`
/// or `../file`, it could refer to a file outside of the directory.
fn entry_name(buf: &[u8]) -> Result<&OsStr> {
    let name = OsStr::from_bytes(CStr::from_bytes_until_nul(buf)?.to_bytes());
    let bytes = name.as_bytes();
    if matches!(bytes, b"" | b"." | b"..") || bytes.contains(&b'/') {
        return error::InvalidFileName { name }.fail();
    }
    Ok(name)
}

/// Splits "a\0b\0" into the two NUL-terminated strings.
fn two_names(buf: &[u8]) -> Result<(&[u8], &[u8])> {
    let Some(nul) = buf.iter().position(|b| *b == 0) else {
        return Err(io::Error::from_raw_os_error(libc::EINVAL))?;
    };
    Ok((&buf[..=nul], &buf[nul + 1..]))
}

fn c_string(name: &OsStr) -> Result<CString> {
    match CString::new(name.as_bytes()) {
        Ok(s) => Ok(s),
        Err(_) => Err(io::Error::from_raw_os_error(libc::EINVAL))?,
    }
}

fn cvt(ret: libc::c_int) -> io::Result<libc::c_int> {
    if ret < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(ret)
    }
}

fn open_at(dir: RawFd, name: &CStr, flags: i32, mode: u32) -> io::Result<OwnedFd> {
    let fd = cvt(unsafe { libc::openat(dir, name.as_ptr(), flags, mode as libc::c_uint) })?;
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn stat_at(dir: RawFd, name: &CStr) -> io::Result<libc::stat> {
    let mut st = MaybeUninit::<libc::stat>::zeroed();
    cvt(unsafe {
        libc::fstatat(
            dir,
            name.as_ptr(),
            st.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    })?;
    Ok(unsafe { st.assume_init() })
}

fn stat_fd(fd: RawFd) -> io::Result<libc::stat> {
    let mut st = MaybeUninit::<libc::stat>::zeroed();
    cvt(unsafe { libc::fstat(fd, st.as_mut_ptr()) })?;
    Ok(unsafe { st.assume_init() })
}

fn dirent_type(d_type: u8) -> FuseDirentType {
    match d_type {
        libc::DT_DIR => FuseDirentType::DIR,
        libc::DT_REG => FuseDirentType::REG,
        libc::DT_LNK => FuseDirentType::LNK,
        libc::DT_SOCK => FuseDirentType::SOCK,
        libc::DT_FIFO => FuseDirentType::FIFO,
        libc::DT_CHR => FuseDirentType::CHR,
        libc::DT_BLK => FuseDirentType::BLK,
        _ => FuseDirentType::UNKNOWN,
    }
}

#[derive(Debug)]
struct DirEntry {
    ino: u64,
    type_: FuseDirentType,
    name: Box<OsStr>,
}

/// Reads a directory's entries, without "." and "..". Takes the fd.
fn list_dir(fd: OwnedFd) -> io::Result<Vec<DirEntry>> {
    let dir = unsafe { libc::fdopendir(fd.as_raw_fd()) };
    if dir.is_null() {
        return Err(io::Error::last_os_error());
    }
    // closedir() closes the fd now.
    std::mem::forget(fd);
    let mut entries = Vec::new();
    loop {
        // readdir() reports errors only through errno.
        unsafe { *errno_location() = 0 };
        let ent = unsafe { libc::readdir(dir) };
        if ent.is_null() {
            let err = io::Error::last_os_error();
            unsafe { libc::closedir(dir) };
            if err.raw_os_error() == Some(0) {
                return Ok(entries);
            }
            return Err(err);
        }
        let ent = unsafe { &*ent };
        let name = unsafe { CStr::from_ptr(ent.d_name.as_ptr()) };
        let name = OsStr::from_bytes(name.to_bytes());
        if matches!(name.as_bytes(), b"." | b"..") {
            continue;
        }
        entries.push(DirEntry {
            ino: ent.d_ino as u64,
            type_: dirent_type(ent.d_type),
            name: name.into(),
        });
    }
}

#[cfg(target_os = "macos")]
unsafe fn errno_location() -> *mut libc::c_int {
    unsafe { libc::__error() }
}

#[cfg(target_os = "linux")]
unsafe fn errno_location() -> *mut libc::c_int {
    unsafe { libc::__errno_location() }
}

#[derive(Debug)]
enum Handle {
    Dir(Vec<DirEntry>),
    File(File),
}

#[derive(Debug)]
struct OpenHandle {
    node: u64,
    handle: Handle,
}

#[derive(Debug)]
struct Node {
    lookup_count: u64,
    /// Relative to the shared directory; empty for the root.
    path: PathBuf,
}

#[derive(Debug)]
pub struct Passthrough {
    root: OwnedFd,
    nodes: HashMap<u64, Node>,
    ids: HashMap<PathBuf, u64>,
    next_id: u64,
    handles: HashMap<u64, OpenHandle>,
    next_fh: u64,
    owner: Option<(u32, u32)>,
    dax_region: Option<Box<dyn DaxRegion>>,
}

impl Passthrough {
    #[allow(clippy::boxed_local)]
    pub fn new(path: Box<Path>) -> Result<Self> {
        let path = c_string(path.as_os_str())?;
        let root = open_at(
            libc::AT_FDCWD,
            &path,
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            0,
        )?;
        let node = Node {
            lookup_count: 1,
            path: PathBuf::new(),
        };
        Ok(Passthrough {
            root,
            nodes: HashMap::from([(FUSE_ROOT_ID, node)]),
            ids: HashMap::from([(PathBuf::new(), FUSE_ROOT_ID)]),
            next_id: FUSE_ROOT_ID + 1,
            handles: HashMap::new(),
            next_fh: 1,
            owner: None,
            dax_region: None,
        })
    }

    /// Presents every file as owned by `uid`:`gid`, the way Docker Desktop
    /// shows a container's user the files of a host folder; the guest's
    /// requests to change ownership then succeed without changing anything.
    /// Without this the guest sees the host's ids, and a guest user other
    /// than the host's cannot write.
    pub fn with_owner(mut self, uid: u32, gid: u32) -> Self {
        self.owner = Some((uid, gid));
        self
    }

    fn node_path(&self, id: u64) -> Result<&Path> {
        match self.nodes.get(&id) {
            Some(node) => Ok(&node.path),
            None => error::NodeId { id }.fail(),
        }
    }

    /// Opens the directory `rel` (relative to the share) without following
    /// a symbolic link anywhere on the way.
    fn walk_dir(&self, rel: &Path) -> Result<OwnedFd> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let mut fd = open_at(self.root.as_raw_fd(), c".", flags, 0)?;
        for c in rel.components() {
            let Component::Normal(name) = c else {
                return Err(io::Error::from_raw_os_error(libc::EINVAL))?;
            };
            fd = open_at(fd.as_raw_fd(), &c_string(name)?, flags, 0)?;
        }
        Ok(fd)
    }

    /// The directory holding `rel`, and its name in it ("." for the root).
    fn parent_of(&self, rel: &Path) -> Result<(OwnedFd, CString)> {
        match (rel.parent(), rel.file_name()) {
            (Some(parent), Some(name)) => Ok((self.walk_dir(parent)?, c_string(name)?)),
            _ => Ok((self.walk_dir(Path::new(""))?, c".".into())),
        }
    }

    /// The directory node `parent`, and the path and name of `name` in it.
    fn child_of(&self, parent: u64, name: &[u8]) -> Result<(OwnedFd, PathBuf, CString)> {
        let name = entry_name(name)?;
        let dir_path = self.node_path(parent)?;
        let dir = self.walk_dir(dir_path)?;
        Ok((dir, dir_path.join(name), c_string(name)?))
    }

    fn stat_node(&self, id: u64) -> Result<libc::stat> {
        let (dir, name) = self.parent_of(self.node_path(id)?)?;
        Ok(stat_at(dir.as_raw_fd(), &name)?)
    }

    fn attr(&self, st: &libc::stat) -> FuseAttr {
        let (uid, gid) = self.owner.unwrap_or((st.st_uid, st.st_gid));
        FuseAttr {
            ino: st.st_ino as _,
            size: st.st_size as _,
            blocks: st.st_blocks as _,
            atime: st.st_atime as _,
            mtime: st.st_mtime as _,
            ctime: st.st_ctime as _,
            atimensec: st.st_atime_nsec as _,
            mtimensec: st.st_mtime_nsec as _,
            ctimensec: st.st_ctime_nsec as _,
            mode: st.st_mode as _,
            nlink: st.st_nlink as _,
            uid,
            gid,
            rdev: st.st_rdev as _,
            blksize: st.st_blksize as _,
            flags: 0,
        }
    }

    fn attr_out(&self, st: &libc::stat) -> FuseAttrOut {
        FuseAttrOut {
            attr_valid: CACHE_TTL,
            attr_valid_nsec: 0,
            attr: self.attr(st),
            dummy: 0,
        }
    }

    /// The node for `path`, counting one more lookup of it.
    fn entry(&mut self, path: PathBuf, st: &libc::stat) -> FuseEntryOut {
        let nodeid = match self.ids.get(&path) {
            Some(&id) => {
                if let Some(node) = self.nodes.get_mut(&id) {
                    node.lookup_count += 1;
                }
                id
            }
            None => {
                let id = self.next_id;
                self.next_id += 1;
                self.ids.insert(path.clone(), id);
                self.nodes.insert(
                    id,
                    Node {
                        lookup_count: 1,
                        path,
                    },
                );
                id
            }
        };
        FuseEntryOut {
            nodeid,
            generation: 0,
            entry_valid: CACHE_TTL,
            attr_valid: CACHE_TTL,
            entry_valid_nsec: 0,
            attr_valid_nsec: 0,
            attr: self.attr(st),
        }
    }

    fn forget_one(&mut self, id: u64, nlookup: u64) -> Result<()> {
        let Some(node) = self.nodes.get_mut(&id) else {
            return error::NodeId { id }.fail();
        };
        log::trace!(
            "forget: {:?}, ref_count {}, remove {nlookup}",
            node.path,
            node.lookup_count
        );
        node.lookup_count = node.lookup_count.saturating_sub(nlookup);
        if node.lookup_count == 0 && id != FUSE_ROOT_ID {
            let node = self.nodes.remove(&id).unwrap();
            if self.ids.get(&node.path) == Some(&id) {
                self.ids.remove(&node.path);
            }
        }
        Ok(())
    }

    fn add_handle(&mut self, node: u64, handle: Handle) -> u64 {
        let fh = self.next_fh;
        self.next_fh += 1;
        self.handles.insert(fh, OpenHandle { node, handle });
        fh
    }

    fn file(&self, fh: u64) -> Result<&File> {
        match self.handles.get(&fh) {
            Some(OpenHandle {
                handle: Handle::File(f),
                ..
            }) => Ok(f),
            _ => error::FileNotOpened.fail(),
        }
    }

    /// After a rename, the nodes at and below `src` are at `dst`.
    fn moved(&mut self, src: &Path, dst: &Path) {
        if let Some(id) = self.ids.remove(dst) {
            // Replaced: the node stays valid for the guest, under no path.
            if let Some(node) = self.nodes.get_mut(&id) {
                node.path = PathBuf::from(format!("\0replaced-{id}"));
            }
        }
        let mut renamed = Vec::new();
        for (id, node) in self.nodes.iter_mut() {
            if let Ok(rest) = node.path.strip_prefix(src) {
                let new = if rest.as_os_str().is_empty() {
                    dst.to_path_buf()
                } else {
                    dst.join(rest)
                };
                renamed.push((std::mem::replace(&mut node.path, new.clone()), new, *id));
            }
        }
        for (old, _, _) in &renamed {
            self.ids.remove(old);
        }
        for (_, new, id) in renamed {
            self.ids.insert(new, id);
        }
    }

    fn unlinked(&mut self, path: &Path) {
        if let Some(id) = self.ids.remove(path)
            && let Some(node) = self.nodes.get_mut(&id)
        {
            node.path = PathBuf::from(format!("\0unlinked-{id}"));
        }
    }
}

impl Fuse for Passthrough {
    fn init(&mut self, _hdr: &FuseInHeader, in_: &FuseInitIn) -> Result<FuseInitOut> {
        Ok(FuseInitOut {
            major: FUSE_KERNEL_VERSION,
            minor: FUSE_KERNEL_MINOR_VERSION,
            max_readahead: in_.max_readahead,
            flags: 0,
            max_background: u16::MAX,
            congestion_threshold: (u16::MAX / 4) * 3,
            max_write: MAX_BUFFER_SIZE,
            time_gran: 1,
            max_pages: 256,
            map_alignment: 0,
            flags2: 0,
            ..Default::default()
        })
    }

    fn set_dax_region(&mut self, dax_window: Box<dyn DaxRegion>) {
        self.dax_region = Some(dax_window)
    }

    fn get_attr(&mut self, hdr: &FuseInHeader, in_: &FuseGetattrIn) -> Result<FuseAttrOut> {
        log::trace!("get_attr: {in_:?} {:?}", self.node_path(hdr.nodeid)?);
        let flag = FuseGetattrFlag::from_bits_retain(in_.getattr_flags);
        let st = if flag.contains(FuseGetattrFlag::FH) {
            match self.handles.get(&in_.fh) {
                Some(OpenHandle {
                    node,
                    handle: Handle::File(f),
                }) if *node == hdr.nodeid => stat_fd(f.as_raw_fd())?,
                Some(OpenHandle { node, .. }) if *node == hdr.nodeid => {
                    self.stat_node(hdr.nodeid)?
                }
                _ => return error::InvalidFileHandle.fail(),
            }
        } else {
            self.stat_node(hdr.nodeid)?
        };
        Ok(self.attr_out(&st))
    }

    fn set_attr(&mut self, hdr: &FuseInHeader, in_: &FuseSetattrIn) -> Result<FuseAttrOut> {
        let path = self.node_path(hdr.nodeid)?.to_path_buf();
        log::trace!("set_attr: {in_:?} {path:?}");
        let (dir, name) = self.parent_of(&path)?;
        let fd = if in_.valid & fattr::FH != 0 {
            Some(self.file(in_.fh)?.as_raw_fd())
        } else {
            None
        };
        if in_.valid & fattr::MODE != 0 {
            let mode = (in_.mode & 0o7777) as libc::mode_t;
            match fd {
                Some(fd) => cvt(unsafe { libc::fchmod(fd, mode) })?,
                None => cvt(unsafe {
                    libc::fchmodat(
                        dir.as_raw_fd(),
                        name.as_ptr(),
                        mode,
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                })?,
            };
        }
        if in_.valid & (fattr::UID | fattr::GID) != 0 && self.owner.is_none() {
            let uid = if in_.valid & fattr::UID != 0 {
                in_.uid
            } else {
                u32::MAX
            };
            let gid = if in_.valid & fattr::GID != 0 {
                in_.gid
            } else {
                u32::MAX
            };
            cvt(unsafe {
                libc::fchownat(
                    dir.as_raw_fd(),
                    name.as_ptr(),
                    uid,
                    gid,
                    libc::AT_SYMLINK_NOFOLLOW,
                )
            })?;
        }
        if in_.valid & fattr::SIZE != 0 {
            let size = in_.size as libc::off_t;
            match fd {
                Some(fd) => cvt(unsafe { libc::ftruncate(fd, size) })?,
                None => {
                    let f = open_at(
                        dir.as_raw_fd(),
                        &name,
                        libc::O_WRONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        0,
                    )?;
                    cvt(unsafe { libc::ftruncate(f.as_raw_fd(), size) })?
                }
            };
        }
        if in_.valid & (fattr::ATIME | fattr::MTIME | fattr::ATIME_NOW | fattr::MTIME_NOW) != 0 {
            let time = |set: u32, now: u32, sec: u64, nsec: u32| libc::timespec {
                tv_sec: sec as _,
                tv_nsec: if in_.valid & now != 0 {
                    libc::UTIME_NOW
                } else if in_.valid & set != 0 {
                    nsec as _
                } else {
                    libc::UTIME_OMIT
                },
            };
            let times = [
                time(fattr::ATIME, fattr::ATIME_NOW, in_.atime, in_.atimensec),
                time(fattr::MTIME, fattr::MTIME_NOW, in_.mtime, in_.mtimensec),
            ];
            match fd {
                Some(fd) => cvt(unsafe { libc::futimens(fd, times.as_ptr()) })?,
                None => cvt(unsafe {
                    libc::utimensat(
                        dir.as_raw_fd(),
                        name.as_ptr(),
                        times.as_ptr(),
                        libc::AT_SYMLINK_NOFOLLOW,
                    )
                })?,
            };
        }
        let st = match fd {
            Some(fd) => stat_fd(fd)?,
            None => stat_at(dir.as_raw_fd(), &name)?,
        };
        Ok(self.attr_out(&st))
    }

    fn open_dir(&mut self, hdr: &FuseInHeader, in_: &FuseOpenIn) -> Result<FuseOpenOut> {
        let path = self.node_path(hdr.nodeid)?;
        log::trace!("open_dir: {in_:?} {path:?}");
        let entries = list_dir(self.walk_dir(path)?)?;
        let fh = self.add_handle(hdr.nodeid, Handle::Dir(entries));
        Ok(FuseOpenOut {
            fh,
            open_flags: 0,
            backing_id: 0,
        })
    }

    fn read_dir(
        &mut self,
        _hdr: &FuseInHeader,
        in_: &FuseReadIn,
        bufs: &mut [IoSliceMut],
    ) -> Result<usize> {
        let Some(OpenHandle {
            handle: Handle::Dir(entries),
            ..
        }) = self.handles.get(&in_.fh)
        else {
            return error::DirNotOpened.fail();
        };

        let mut total_len = 0;
        let mut rem: usize = bufs.iter().map(|b| b.len()).sum();
        let mut cur = 0;
        let mut off = 0;

        // The offset of an entry is the index of the next one.
        for (index, e) in entries.iter().enumerate().skip(in_.offset as usize) {
            let name = e.name.as_bytes();
            let namelen = name.len();
            let dir_entry = FuseDirent {
                ino: e.ino,
                off: index as u64 + 1,
                namelen: namelen as _,
                type_: e.type_,
                name: PhantomData,
            };
            let aligned_namelen = align_up_ty!(namelen, FuseDirent);
            let len = size_of_val(&dir_entry) + aligned_namelen;
            if len > rem {
                break;
            }
            let padding = [0u8; align_of::<FuseDirent>()];
            for mut src in [
                dir_entry.as_bytes(),
                name,
                &padding[..aligned_namelen - namelen],
            ] {
                while !src.is_empty() {
                    let dst = &mut bufs[cur][off..];
                    let n = dst.len().min(src.len());
                    dst[..n].copy_from_slice(&src[..n]);
                    src = &src[n..];
                    off += n;
                    if off == bufs[cur].len() {
                        cur += 1;
                        off = 0;
                    }
                }
            }
            rem -= len;
            total_len += len;
        }

        Ok(total_len)
    }

    fn release_dir(&mut self, _hdr: &FuseInHeader, in_: &FuseReleaseIn) -> Result<()> {
        log::trace!("release_dir: {in_:?}");
        self.handles.remove(&in_.fh);
        Ok(())
    }

    fn release(&mut self, _hdr: &FuseInHeader, in_: &FuseReleaseIn) -> Result<()> {
        log::trace!("release: {in_:?}");
        self.handles.remove(&in_.fh);
        Ok(())
    }

    fn lookup(&mut self, hdr: &FuseInHeader, in_: &[u8]) -> Result<FuseEntryOut> {
        let (dir, path, name) = self.child_of(hdr.nodeid, in_)?;
        log::trace!("lookup: {path:?}");
        let st = stat_at(dir.as_raw_fd(), &name)?;
        Ok(self.entry(path, &st))
    }

    fn forget(&mut self, hdr: &FuseInHeader, in_: &FuseForgetIn) -> Result<()> {
        self.forget_one(hdr.nodeid, in_.nlookup)
    }

    fn batch_forget(
        &mut self,
        _hdr: &FuseInHeader,
        in_: &FuseBatchForgetIn,
        buf: &[u8],
    ) -> Result<()> {
        let mut rest = buf;
        for _ in 0..in_.count {
            let Ok((one, r)) = FuseForgetOne::read_from_prefix(rest) else {
                return Err(io::Error::from_raw_os_error(libc::EINVAL))?;
            };
            // A node the guest forgets twice is no reason to stop.
            let _ = self.forget_one(one.nodeid, one.nlookup);
            rest = r;
        }
        Ok(())
    }

    fn open(&mut self, hdr: &FuseInHeader, in_: &FuseOpenIn) -> Result<FuseOpenOut> {
        let path = self.node_path(hdr.nodeid)?;
        log::trace!("open: {path:?} {in_:?}");
        let flags = host_o_flags(in_.flags)? & !(libc::O_CREAT | libc::O_EXCL);
        let (dir, name) = self.parent_of(path)?;
        let fd = open_at(dir.as_raw_fd(), &name, flags, 0)?;
        let fh = self.add_handle(hdr.nodeid, Handle::File(File::from(fd)));
        Ok(FuseOpenOut {
            fh,
            open_flags: 0,
            backing_id: 0,
        })
    }

    fn read(
        &mut self,
        hdr: &FuseInHeader,
        in_: &FuseReadIn,
        iov: &mut [IoSliceMut],
    ) -> Result<usize> {
        log::trace!("read: {hdr:?} {in_:?}");
        let mut file = self.file(in_.fh)?;
        // TODO: use `read_vectored_at`
        // https://github.com/rust-lang/rust/issues/89517
        file.seek(SeekFrom::Start(in_.offset))?;
        let size = file.read_vectored(iov)?;
        Ok(size)
    }

    fn flush(&mut self, hdr: &FuseInHeader, in_: &FuseFlushIn) -> Result<()> {
        log::trace!("flush: {hdr:?} {in_:?}");
        Ok(())
    }

    fn fsync(&mut self, _hdr: &FuseInHeader, in_: &FuseFsyncIn) -> Result<()> {
        match self.handles.get(&in_.fh) {
            Some(OpenHandle {
                handle: Handle::File(f),
                ..
            }) => Ok(f.sync_all()?),
            // FSYNCDIR: the directory's entries are on the host already.
            Some(_) => Ok(()),
            None => error::FileNotOpened.fail(),
        }
    }

    fn syncfs(&mut self, hdr: &FuseInHeader, in_: &FuseSyncfsIn) -> Result<()> {
        log::trace!("syncfs: {hdr:?} {in_:?}");
        Ok(())
    }

    fn create(
        &mut self,
        hdr: &FuseInHeader,
        in_: &FuseCreateIn,
        buf: &[u8],
    ) -> Result<FuseCreateOut> {
        let flags = host_o_flags(in_.flags)? | libc::O_CREAT;
        let (dir, path, name) = self.child_of(hdr.nodeid, buf)?;
        log::trace!("create: {path:?} {in_:?}");
        let fd = open_at(
            dir.as_raw_fd(),
            &name,
            flags,
            in_.mode & !in_.umask & 0o7777,
        )?;
        let st = stat_fd(fd.as_raw_fd())?;
        let entry = self.entry(path, &st);
        let fh = self.add_handle(entry.nodeid, Handle::File(File::from(fd)));
        Ok(FuseCreateOut {
            entry,
            open: FuseOpenOut {
                fh,
                open_flags: 0,
                backing_id: 0,
            },
        })
    }

    fn write(
        &mut self,
        _hdr: &FuseInHeader,
        in_: &FuseWriteIn,
        buf: &[IoSlice],
    ) -> Result<FuseWriteOut> {
        let mut file = self.file(in_.fh)?;
        // TODO: use `write_vectored_at`
        // https://github.com/rust-lang/rust/issues/89517
        file.seek(SeekFrom::Start(in_.offset))?;
        let size = file.write_vectored(buf)? as u32;
        Ok(FuseWriteOut { size, padding: 0 })
    }

    fn mkdir(&mut self, hdr: &FuseInHeader, in_: &FuseMkdirIn, buf: &[u8]) -> Result<FuseEntryOut> {
        let (dir, path, name) = self.child_of(hdr.nodeid, buf)?;
        log::trace!("mkdir: {path:?} {in_:?}");
        let mode = (in_.mode & !in_.umask & 0o7777) as libc::mode_t;
        cvt(unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), mode) })?;
        let st = stat_at(dir.as_raw_fd(), &name)?;
        Ok(self.entry(path, &st))
    }

    fn symlink(&mut self, hdr: &FuseInHeader, in_: &[u8]) -> Result<FuseEntryOut> {
        let (name, target) = two_names(in_)?;
        let target = CStr::from_bytes_until_nul(target)?;
        let (dir, path, name) = self.child_of(hdr.nodeid, name)?;
        log::trace!("symlink: {path:?} -> {target:?}");
        cvt(unsafe { libc::symlinkat(target.as_ptr(), dir.as_raw_fd(), name.as_ptr()) })?;
        let st = stat_at(dir.as_raw_fd(), &name)?;
        Ok(self.entry(path, &st))
    }

    fn read_link(&mut self, hdr: &FuseInHeader) -> Result<Vec<u8>> {
        let (dir, name) = self.parent_of(self.node_path(hdr.nodeid)?)?;
        let mut buf = vec![0u8; libc::PATH_MAX as usize];
        let len = unsafe {
            libc::readlinkat(
                dir.as_raw_fd(),
                name.as_ptr(),
                buf.as_mut_ptr() as *mut libc::c_char,
                buf.len(),
            )
        };
        if len < 0 {
            Err(io::Error::last_os_error())?;
        }
        buf.truncate(len as usize);
        Ok(buf)
    }

    fn link(&mut self, hdr: &FuseInHeader, in_: &FuseLinkIn, buf: &[u8]) -> Result<FuseEntryOut> {
        let (old_dir, old_name) = self.parent_of(self.node_path(in_.oldnodeid)?)?;
        let (dir, path, name) = self.child_of(hdr.nodeid, buf)?;
        log::trace!("link: {path:?}");
        cvt(unsafe {
            libc::linkat(
                old_dir.as_raw_fd(),
                old_name.as_ptr(),
                dir.as_raw_fd(),
                name.as_ptr(),
                0,
            )
        })?;
        let st = stat_at(dir.as_raw_fd(), &name)?;
        Ok(self.entry(path, &st))
    }

    fn statfs(&mut self, _hdr: &FuseInHeader) -> Result<FuseStatfsOut> {
        let mut st = MaybeUninit::<libc::statvfs>::zeroed();
        cvt(unsafe { libc::fstatvfs(self.root.as_raw_fd(), st.as_mut_ptr()) })?;
        let st = unsafe { st.assume_init() };
        Ok(FuseStatfsOut {
            st: FuseKstatfs {
                blocks: st.f_blocks as _,
                bfree: st.f_bfree as _,
                bavail: st.f_bavail as _,
                files: st.f_files as _,
                ffree: st.f_ffree as _,
                bsize: st.f_bsize as _,
                namelen: st.f_namemax as _,
                frsize: st.f_frsize as _,
                padding: 0,
                spare: [0; 6],
            },
        })
    }

    fn unlink(&mut self, hdr: &FuseInHeader, in_: &[u8]) -> Result<()> {
        let (dir, path, name) = self.child_of(hdr.nodeid, in_)?;
        log::trace!("unlink: {path:?}");
        cvt(unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) })?;
        self.unlinked(&path);
        Ok(())
    }

    fn rmdir(&mut self, hdr: &FuseInHeader, in_: &[u8]) -> Result<()> {
        let (dir, path, name) = self.child_of(hdr.nodeid, in_)?;
        log::trace!("rmdir: {path:?}");
        cvt(unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), libc::AT_REMOVEDIR) })?;
        self.unlinked(&path);
        Ok(())
    }

    fn rename(&mut self, hdr: &FuseInHeader, in_: &FuseRenameIn, buf: &[u8]) -> Result<()> {
        let in2 = FuseRename2In {
            newdir: in_.newdir,
            flags: 0,
            padding: 0,
        };
        self.rename2(hdr, &in2, buf)
    }

    fn rename2(&mut self, hdr: &FuseInHeader, in_: &FuseRename2In, buf: &[u8]) -> Result<()> {
        let (p1, p2) = two_names(buf)?;
        let flag = RenameFlag::from_bits_retain(in_.flags);
        if !(flag - RenameFlag::NOREPLACE).is_empty() {
            return error::Unsupported {
                op: FuseOpcode::RENAME2,
                flag: flag.bits(),
            }
            .fail();
        }
        let (src_dir, src, src_name) = self.child_of(hdr.nodeid, p1)?;
        let (dst_dir, dst, dst_name) = self.child_of(in_.newdir, p2)?;
        log::trace!("rename: {src:?} -> {dst:?} {flag:?}");
        if flag.contains(RenameFlag::NOREPLACE) {
            rename_noreplace(&src_dir, &src_name, &dst_dir, &dst_name)?;
        } else {
            cvt(unsafe {
                libc::renameat(
                    src_dir.as_raw_fd(),
                    src_name.as_ptr(),
                    dst_dir.as_raw_fd(),
                    dst_name.as_ptr(),
                )
            })?;
        }
        self.moved(&src, &dst);
        Ok(())
    }

    fn setup_mapping(&mut self, hdr: &FuseInHeader, in_: &FuseSetupmappingIn) -> Result<()> {
        let Some(dax_region) = &self.dax_region else {
            return Err(io::Error::from_raw_os_error(libc::ENOSYS))?;
        };
        let fd = self.file(in_.fh)?;

        let flag = FuseSetupmappingFlag::from_bits_retain(in_.flags);
        dax_region.map(in_.moffset, fd, in_.foffset, in_.len, flag)?;

        log::trace!(
            "setup_mapping: offset = {:#x}, node = {:#x}",
            in_.moffset,
            hdr.nodeid
        );

        Ok(())
    }

    fn remove_mapping(&mut self, _hdr: &FuseInHeader, in_: &[u8]) -> Result<()> {
        let Some(dax_region) = &self.dax_region else {
            return Err(io::Error::from_raw_os_error(libc::ENOSYS))?;
        };

        let Ok((h, mut remain)) = FuseRemovemappingIn::ref_from_prefix(in_) else {
            return Err(io::Error::from_raw_os_error(libc::EINVAL))?;
        };

        for _ in 0..h.count {
            let Ok((one, r)) = FuseRemovemappingOne::read_from_prefix(remain) else {
                return Err(io::Error::from_raw_os_error(libc::EINVAL))?;
            };
            dax_region.unmap(one.moffset, one.len)?;
            log::trace!(
                "remove_mapping: offset = {:#x}, size = {:#x}",
                one.moffset,
                one.len
            );

            remain = r;
        }

        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn rename_noreplace(src_dir: &OwnedFd, src: &CStr, dst_dir: &OwnedFd, dst: &CStr) -> Result<()> {
    cvt(unsafe {
        libc::renameatx_np(
            src_dir.as_raw_fd(),
            src.as_ptr(),
            dst_dir.as_raw_fd(),
            dst.as_ptr(),
            libc::RENAME_EXCL,
        )
    })?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn rename_noreplace(src_dir: &OwnedFd, src: &CStr, dst_dir: &OwnedFd, dst: &CStr) -> Result<()> {
    cvt(unsafe {
        libc::renameat2(
            src_dir.as_raw_fd(),
            src.as_ptr(),
            dst_dir.as_raw_fd(),
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    })?;
    Ok(())
}
