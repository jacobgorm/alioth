// Copyright 2024 Google LLC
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

use std::fs::{File, OpenOptions};
use std::io::{IoSlice, IoSliceMut, Read};
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;

#[cfg(target_os = "linux")]
use io_uring::cqueue::Entry as Cqe;
#[cfg(target_os = "linux")]
use io_uring::opcode;
#[cfg(target_os = "linux")]
use io_uring::types::{Fd, FsyncFlags};
use mio::Registry;
use mio::event::Event;
use serde::Deserialize;
use serde_aco::Help;
use snafu::ResultExt;
use zerocopy::{FromBytes, FromZeros, Immutable, IntoBytes};

#[cfg(feature = "swap-disk")]
use crate::blk::swap::SwapDisk;
use crate::sync::notifier::Notifier;
use crate::virtio::dev::{DevSpec, Virtio, WorkerParam};
use crate::virtio::queue::{DescChain, Status as QStatus, VirtQueue};
use crate::virtio::worker::WorkerApi;
#[cfg(target_os = "linux")]
use crate::virtio::worker::io_uring::{ActiveIoUring, BufferAction, IoUring, VirtioIoUring};
use crate::virtio::worker::mio::{ActiveMio, Mio, VirtioMio};
use crate::virtio::{DeviceId, FEATURE_BUILT_IN, IrqSender, Result, error};
use crate::{bitflags, consts, impl_mmio_for_zerocopy};

consts! {
    pub struct RequestType(u32) {
        IN = 0;
        OUT = 1;
        FLUSH = 4;
        GET_ID = 8;
        GET_LIFETIME = 10;
        DISCARD = 11;
        WRITE_ZEROES = 13;
        SECURE_ERASE = 14;
    }
}

consts! {
    pub struct Status(u8) {
        OK = 0;
        IOERR = 1;
        UNSUPP = 2;
    }
}

#[repr(C)]
#[derive(Debug, FromBytes)]
pub struct Request {
    type_: RequestType,
    reserved: u32,
    sector: u64,
}

pub const VIRTIO_BLK_ID_SIZE: usize = 20;

const SECTOR_SIZE: usize = 1 << 9;

/// Size of one `virtio_blk_discard_write_zeroes` segment.
const DISCARD_SEGMENT_SIZE: usize = 16;

bitflags! {
    pub struct BlockFeature(u128) {
        SIZE_MAX = 1 << 1;
        SEG_MAX = 1 << 2;
        GEOMETRY = 1 << 4;
        RO = 1 << 5;
        BLK_SIZE = 1 << 6;
        FLUSH = 1 << 9;
        TOPOLOGY = 1 << 10;
        CONFIG_WCE = 1 << 11;
        MQ = 1 << 12;
        DISCARD = 1 << 13;
        WRITE_ZEROS = 1 << 14;
        LIFETIME = 1 << 15;
        SECURE_ERASE = 1 << 16;
    }
}

#[derive(Debug, Default, FromZeros, Immutable, IntoBytes)]
#[repr(C)]
pub struct BlockConfig {
    capacity: u64,
    size_max: u32,
    seg_max: u32,

    // geometry
    cylinders: u16,
    heads: u8,
    sectors: u8,

    blk_size: u32,

    // topology
    physical_block_exp: u8,
    alignment_offset: u8,
    min_io_size: u16,
    opt_io_size: u32,

    writeback: u8,
    unused0: u8,
    num_queues: u16,
    max_discard_sectors: u32,
    max_discard_seg: u32,
    discard_sector_alignment: u32,
    max_write_zeroes_sectors: u32,
    max_write_zeroes_seg: u32,
    write_zeroes_may_unmap: u8,
    _unused1: [u8; 3],
    max_secure_erase_sectors: u32,
    max_secure_erase_seg: u32,
    secure_erase_sector_alignment: u32,
}
impl_mmio_for_zerocopy!(BlockConfig);

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Help)]
pub struct BlkFileSpec {
    /// Path to a raw-formatted disk image.
    pub path: Box<Path>,
    /// Set the device as readonly. [default: false]
    #[serde(default)]
    pub readonly: bool,
    /// System API for asynchronous IO.
    #[serde(default)]
    pub api: WorkerApi,
}

impl DevSpec for BlkFileSpec {
    type Device = Block;

    fn build(self, name: impl Into<Arc<str>>) -> Result<Block> {
        Block::new(self, name)
    }
}

/// A VirtIO block device backed by a mindcastle block-swap image.
#[cfg(feature = "swap-disk")]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Help)]
pub struct SwapDiskSpec {
    /// Path to a mindcastle `.swap` image.
    pub path: Box<Path>,
    /// System API for asynchronous IO. Swap requests are completed
    /// synchronously on the device worker, so this only selects the event
    /// loop that drives the queues. [default: mio]
    #[serde(default)]
    pub api: WorkerApi,
}

#[cfg(feature = "swap-disk")]
impl DevSpec for SwapDiskSpec {
    type Device = Block;

    fn build(self, name: impl Into<Arc<str>>) -> Result<Block> {
        Block::new_swap(self, name)
    }
}

/// Reads exactly `buf.len()` bytes at `offset` from a file, serving the
/// bytes beyond EOF as zeroes.
///
/// The device capacity is the file size rounded up to whole 512-byte
/// sectors, so a sector-aligned read that covers an unaligned tail
/// legitimately extends past EOF. Such reads are filled with zeroes; a
/// read that starts beyond EOF (beyond the device capacity) remains an
/// error.
fn read_exact_zero_tail(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let read = file.read_at(&mut buf[filled..], offset + filled as u64)?;
        if read == 0 {
            if filled == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            buf[filled..].fill(0);
            return Ok(());
        }
        filled += read;
    }
    Ok(())
}

/// The storage behind a VirtIO block device.
#[derive(Debug)]
enum Disk {
    File(File),
    #[cfg(feature = "swap-disk")]
    Swap(SwapDisk),
}

impl Disk {
    /// Returns `true` if the backend has a file descriptor that the io_uring
    /// worker can submit requests against.
    fn has_fd(&self) -> bool {
        matches!(self, Disk::File(_))
    }

    /// Returns `true` if the backend supports discard and write-zeroes.
    fn supports_discard(&self) -> bool {
        match self {
            Disk::File(_) => false,
            #[cfg(feature = "swap-disk")]
            Disk::Swap(_) => true,
        }
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        match self {
            Disk::File(file) => read_exact_zero_tail(file, buf, offset),
            #[cfg(feature = "swap-disk")]
            Disk::Swap(swap) => swap.read_at(offset, buf),
        }
    }

    fn write_all_at(&self, buf: &[u8], offset: u64) -> std::io::Result<()> {
        match self {
            Disk::File(file) => file.write_all_at(buf, offset),
            #[cfg(feature = "swap-disk")]
            Disk::Swap(swap) => swap.write_at(offset, buf),
        }
    }

    fn sync_data(&self) -> std::io::Result<()> {
        match self {
            Disk::File(file) => file.sync_data(),
            #[cfg(feature = "swap-disk")]
            Disk::Swap(swap) => swap.flush(),
        }
    }

    fn discard(&self, offset: u64, len: u64) -> std::io::Result<()> {
        match self {
            Disk::File(_) => {
                let _ = (offset, len);
                Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "discard is not supported",
                ))
            }
            #[cfg(feature = "swap-disk")]
            Disk::Swap(swap) => swap.discard(offset, len),
        }
    }

    fn write_zeroes(&self, offset: u64, len: u64) -> std::io::Result<()> {
        match self {
            Disk::File(_) => {
                let _ = (offset, len);
                Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "write-zeroes is not supported",
                ))
            }
            #[cfg(feature = "swap-disk")]
            Disk::Swap(swap) => swap.write_zeroes(offset, len),
        }
    }

    #[cfg(target_os = "linux")]
    fn as_raw_fd(&self) -> RawFd {
        match self {
            Disk::File(file) => file.as_raw_fd(),
            // Swap requests never reach the io_uring path; they are
            // completed synchronously in `Block::handle_desc`.
            #[cfg(feature = "swap-disk")]
            Disk::Swap(_) => -1,
        }
    }
}

enum BlkRequest<'d, 'm> {
    Done {
        written: u32,
    },
    In {
        data: &'d mut IoSliceMut<'m>,
        offset: u64,
        status: &'d mut u8,
    },
    Out {
        data: &'d IoSlice<'m>,
        offset: u64,
        status: &'d mut u8,
    },
    Flush {
        status: &'d mut u8,
    },
}

#[derive(Debug)]
pub struct Block {
    name: Arc<str>,
    config: Arc<BlockConfig>,
    disk: Disk,
    feature: BlockFeature,
    api: WorkerApi,
}

impl Block {
    pub fn new(spec: BlkFileSpec, name: impl Into<Arc<str>>) -> Result<Self> {
        let access_disk = error::AccessFile {
            path: spec.path.as_ref(),
        };
        let disk = OpenOptions::new()
            .read(true)
            .write(!spec.readonly)
            .open(&spec.path)
            .context(access_disk)?;

        let ctx_lock = error::LockFile {
            path: spec.path.as_ref(),
        };
        if spec.readonly {
            disk.try_lock_shared().context(ctx_lock)
        } else {
            disk.try_lock().context(ctx_lock)
        }?;

        let len = disk.metadata().context(access_disk)?.len();
        let config = BlockConfig {
            // The device capacity is the file size rounded up to whole
            // 512-byte sectors, so an unaligned tail (e.g. a 461-byte file)
            // still appears as a full, NUL-padded sector instead of silently
            // truncating the last bytes. `read_exact_at` serves the bytes
            // beyond EOF as zeroes.
            capacity: len.div_ceil(SECTOR_SIZE as u64),
            num_queues: 1,
            ..Default::default()
        };
        let config = Arc::new(config);
        let mut feature = BlockFeature::FLUSH;
        if spec.readonly {
            feature |= BlockFeature::RO;
        }
        Ok(Block {
            name: name.into(),
            disk: Disk::File(disk),
            config,
            feature,
            api: spec.api,
        })
    }

    /// Opens a block-swap image as the backing store.
    #[cfg(feature = "swap-disk")]
    pub fn new_swap(spec: SwapDiskSpec, name: impl Into<Arc<str>>) -> Result<Self> {
        let swap_open = error::SwapOpen {
            path: spec.path.as_ref(),
        };
        let disk = SwapDisk::open(&spec.path).context(swap_open)?;
        let config = BlockConfig {
            capacity: disk.len() / SECTOR_SIZE as u64,
            num_queues: 1,
            max_discard_sectors: u32::MAX,
            max_discard_seg: 32,
            discard_sector_alignment: 1,
            max_write_zeroes_sectors: u32::MAX,
            max_write_zeroes_seg: 32,
            write_zeroes_may_unmap: 1,
            ..Default::default()
        };
        let config = Arc::new(config);
        let feature = BlockFeature::FLUSH | BlockFeature::DISCARD | BlockFeature::WRITE_ZEROS;
        Ok(Block {
            name: name.into(),
            disk: Disk::Swap(disk),
            config,
            feature,
            api: spec.api,
        })
    }

    fn handle_desc<'d, 'm>(&self, desc: &'d mut DescChain<'m>) -> Result<BlkRequest<'d, 'm>> {
        let [hdr, data_out @ ..] = &desc.readable[..] else {
            return error::InvalidBuffer.fail();
        };
        let Ok(request) = Request::read_from_bytes(hdr) else {
            return error::InvalidBuffer.fail();
        };
        let [data_in @ .., status_buf] = &mut desc.writable[..] else {
            return error::InvalidBuffer.fail();
        };
        let [status] = &mut status_buf[..] else {
            return error::InvalidBuffer.fail();
        };
        let offset = request.sector * SECTOR_SIZE as u64;
        match request.type_ {
            RequestType::IN => {
                let [data] = data_in else {
                    return error::InvalidBuffer.fail();
                };
                if !self.disk.has_fd() {
                    let written = match self.disk.read_exact_at(data, offset) {
                        Ok(()) => {
                            *status = Status::OK.into();
                            data.len() as u32 + 1
                        }
                        Err(e) => {
                            log::error!("{}: read: {e}", self.name);
                            *status = Status::IOERR.into();
                            1
                        }
                    };
                    return Ok(BlkRequest::Done { written });
                }
                Ok(BlkRequest::In {
                    data,
                    offset,
                    status,
                })
            }
            RequestType::OUT => {
                if self.feature.contains(BlockFeature::RO) {
                    log::error!("{}: attempt to write to a read-only device", self.name);
                    *status = Status::IOERR.into();
                    return Ok(BlkRequest::Done { written: 1 });
                }
                let [data] = data_out else {
                    return error::InvalidBuffer.fail();
                };
                if !self.disk.has_fd() {
                    let written = match self.disk.write_all_at(data, offset) {
                        Ok(()) => {
                            *status = Status::OK.into();
                            1
                        }
                        Err(e) => {
                            log::error!("{}: write: {e}", self.name);
                            *status = Status::IOERR.into();
                            1
                        }
                    };
                    return Ok(BlkRequest::Done { written });
                }
                Ok(BlkRequest::Out {
                    data,
                    offset,
                    status,
                })
            }
            RequestType::FLUSH => {
                if !self.disk.has_fd() {
                    let written = match self.disk.sync_data() {
                        Ok(()) => {
                            *status = Status::OK.into();
                            1
                        }
                        Err(e) => {
                            log::error!("{}: flush: {e}", self.name);
                            *status = Status::IOERR.into();
                            1
                        }
                    };
                    return Ok(BlkRequest::Done { written });
                }
                Ok(BlkRequest::Flush { status })
            }
            RequestType::DISCARD | RequestType::WRITE_ZEROES => {
                if !self.disk.supports_discard() {
                    log::error!(
                        "{}: unimplemented op on this disk: {:#x?}",
                        self.name,
                        request.type_
                    );
                    *status = Status::UNSUPP.into();
                    return Ok(BlkRequest::Done { written: 1 });
                }
                let mut segments = Vec::new();
                for slice in data_out {
                    segments.extend_from_slice(slice);
                }
                if segments.is_empty() || segments.len() % DISCARD_SEGMENT_SIZE != 0 {
                    return error::InvalidBuffer.fail();
                }
                let capacity = self.config.capacity * SECTOR_SIZE as u64;
                let result = (|| -> std::io::Result<()> {
                    let (segments, _) = segments.as_chunks::<DISCARD_SEGMENT_SIZE>();
                    for segment in segments {
                        let sector = u64::from_le_bytes(segment[0..8].try_into().unwrap());
                        let num_sectors =
                            u32::from_le_bytes(segment[8..12].try_into().unwrap()) as u64;
                        // The flags only say whether write-zeroes may unmap;
                        // the swap backend writes zeroes either way.
                        let offset = sector.checked_mul(SECTOR_SIZE as u64).ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                "discard offset overflows",
                            )
                        })?;
                        let len = num_sectors.checked_mul(SECTOR_SIZE as u64).ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                "discard length overflows",
                            )
                        })?;
                        let end = offset.checked_add(len).ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                "discard range overflows",
                            )
                        })?;
                        if end > capacity {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                "discard range beyond end of disk",
                            ));
                        }
                        if request.type_ == RequestType::DISCARD {
                            self.disk.discard(offset, len)?;
                        } else {
                            self.disk.write_zeroes(offset, len)?;
                        }
                    }
                    Ok(())
                })();
                match result {
                    Ok(()) => *status = Status::OK.into(),
                    Err(e) => {
                        log::error!("{}: discard/write-zeroes: {e}", self.name);
                        *status = Status::IOERR.into();
                    }
                }
                Ok(BlkRequest::Done { written: 1 })
            }
            RequestType::GET_ID => {
                let mut name_bytes = self.name.as_bytes();
                let count = name_bytes.read_vectored(data_in)? as u32;
                *status = Status::OK.into();
                Ok(BlkRequest::Done { written: 1 + count })
            }
            unknown => {
                log::error!("{}: unimplemented op: {unknown:#x?}", self.name);
                *status = Status::UNSUPP.into();
                Ok(BlkRequest::Done { written: 1 })
            }
        }
    }
}

impl Virtio for Block {
    type Config = BlockConfig;
    type Feature = BlockFeature;

    fn id(&self) -> DeviceId {
        DeviceId::BLOCK
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn num_queues(&self) -> u16 {
        self.config.num_queues
    }

    fn config(&self) -> Arc<BlockConfig> {
        self.config.clone()
    }

    fn feature(&self) -> u128 {
        self.feature.bits() | FEATURE_BUILT_IN
    }

    fn spawn_worker<S>(self, param: WorkerParam<S>) -> Result<(JoinHandle<()>, Arc<Notifier>)>
    where
        S: IrqSender,
    {
        match self.api {
            #[cfg(target_os = "linux")]
            WorkerApi::IoUring => IoUring::spawn_worker(self, param),
            WorkerApi::Mio => Mio::spawn_worker(self, param),
        }
    }
}

impl VirtioMio for Block {
    fn reset(&mut self, _registry: &Registry) {}

    fn activate<Q, S>(
        &mut self,
        _feature: u128,
        _active_mio: &mut ActiveMio<'_, Q, S>,
    ) -> Result<()>
    where
        Q: VirtQueue,
        S: IrqSender,
    {
        Ok(())
    }

    fn handle_event<'a, Q, S>(
        &mut self,
        _event: &Event,
        _active_mio: &mut ActiveMio<'_, Q, S>,
    ) -> Result<()>
    where
        Q: VirtQueue,
        S: IrqSender,
    {
        Ok(())
    }

    fn handle_queue<Q, S>(&mut self, index: u16, active_mio: &mut ActiveMio<'_, Q, S>) -> Result<()>
    where
        Q: VirtQueue,
        S: IrqSender,
    {
        let Some(Some(queue)) = active_mio.queues.get_mut(index as usize) else {
            log::error!("{}: invalid queue index {index}", self.name);
            return Ok(());
        };
        queue.handle_desc(index, active_mio.irq_sender, |chain| {
            let written_len = match Block::handle_desc(self, chain) {
                Err(e) => {
                    log::error!("{}: handle descriptor: {e}", self.name);
                    0
                }
                Ok(BlkRequest::Done { written }) => written,
                Ok(BlkRequest::In {
                    data,
                    offset,
                    status,
                }) => match self.disk.read_exact_at(data, offset) {
                    Ok(_) => {
                        *status = Status::OK.into();
                        data.len() as u32 + 1
                    }
                    Err(e) => {
                        log::error!("{}: read: {e}", self.name);
                        *status = Status::IOERR.into();
                        1
                    }
                },
                Ok(BlkRequest::Out {
                    data,
                    offset,
                    status,
                }) => {
                    match self.disk.write_all_at(data, offset) {
                        Ok(_) => *status = Status::OK.into(),
                        Err(e) => {
                            log::error!("{}: write: {e}", self.name);
                            *status = Status::IOERR.into();
                        }
                    }
                    1
                }
                Ok(BlkRequest::Flush { status }) => {
                    match self.disk.sync_data() {
                        Ok(_) => *status = Status::OK.into(),
                        Err(e) => {
                            log::error!("{}: flush: {e}", self.name);
                            *status = Status::IOERR.into();
                        }
                    }
                    1
                }
            };
            Ok(QStatus::Done { len: written_len })
        })
    }
}

#[cfg(target_os = "linux")]
impl VirtioIoUring for Block {
    fn activate<Q, S>(&mut self, _feature: u128, _ring: &mut ActiveIoUring<'_, Q, S>) -> Result<()>
    where
        S: IrqSender,
        Q: VirtQueue,
    {
        Ok(())
    }

    fn handle_desc(&mut self, _q_index: u16, chain: &mut DescChain) -> Result<BufferAction> {
        let fd = Fd(self.disk.as_raw_fd());
        let action = match Block::handle_desc(self, chain)? {
            BlkRequest::Done { written } => BufferAction::Written(written),
            BlkRequest::In { data, offset, .. } => {
                let read = opcode::Read::new(fd, data.as_mut_ptr(), data.len() as u32)
                    .offset(offset)
                    .build();
                BufferAction::Sqe(read)
            }
            BlkRequest::Out { data, offset, .. } => {
                let write = opcode::Write::new(fd, data.as_ptr(), data.len() as u32)
                    .offset(offset)
                    .build();
                BufferAction::Sqe(write)
            }
            BlkRequest::Flush { .. } => {
                let flush = opcode::Fsync::new(fd).flags(FsyncFlags::DATASYNC).build();
                BufferAction::Sqe(flush)
            }
        };
        Ok(action)
    }

    fn complete_desc(&mut self, q_index: u16, chain: &mut DescChain, cqe: &Cqe) -> Result<u32> {
        let result = cqe.result();
        let status_code = if result >= 0 {
            Status::OK
        } else {
            let err = std::io::Error::from_raw_os_error(-result);
            log::error!("{}: queue-{q_index} io error: {err}", self.name,);
            Status::IOERR
        };
        match Block::handle_desc(self, chain)? {
            BlkRequest::Done { .. } => unreachable!(),
            BlkRequest::Flush { status } => {
                *status = status_code.into();
                Ok(1)
            }
            BlkRequest::In { data, status, .. } => {
                // Reads on a regular file only come back short or empty at
                // the end of file. The device capacity is the file size
                // rounded up to whole 512-byte sectors, so a sector-aligned
                // read covering an unaligned tail legitimately extends past
                // EOF: pad the rest of the guest buffer with zeroes. A read
                // that starts beyond EOF (result 0) stays an error, matching
                // the Mio worker's `read_exact_at`.
                if result >= 0 && result < data.len() as i32 {
                    if result == 0 {
                        *status = Status::IOERR.into();
                    } else {
                        data[result as usize..].fill(0);
                        *status = status_code.into();
                    }
                } else {
                    *status = status_code.into();
                }
                Ok(data.len() as u32 + 1)
            }
            BlkRequest::Out { status, .. } => {
                *status = status_code.into();
                Ok(1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn capacity_is_rounded_up_to_whole_sectors() {
        // A 461-byte image (an unaligned tar, say) must show up as a
        // 1-sector device, not a 0-sector one.
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("unaligned.img");
        File::create(&path)
            .unwrap()
            .write_all(&[0xa5; 461])
            .unwrap();
        let block = Block::new(
            BlkFileSpec {
                path: Box::from(path.as_path()),
                readonly: true,
                api: WorkerApi::default(),
            },
            "test",
        )
        .unwrap();
        assert_eq!(block.config.capacity, 1);
    }

    #[test]
    fn read_of_unaligned_tail_is_zero_padded() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("unaligned.img");
        File::create(&path)
            .unwrap()
            .write_all(&[0xa5; 461])
            .unwrap();
        let file = File::open(&path).unwrap();

        // A full-sector read at offset 0 covers the 461 real bytes and
        // serves the rest of the sector as zeroes.
        let mut buf = [0x5a; 512];
        read_exact_zero_tail(&file, &mut buf, 0).unwrap();
        assert!(buf[..461].iter().all(|&b| b == 0xa5));
        assert!(buf[461..].iter().all(|&b| b == 0));

        // A partial-tail read starting beyond EOF is an error.
        let mut buf = [0u8; 512];
        assert!(read_exact_zero_tail(&file, &mut buf, 512).is_err());

        // Aligned full-file reads are unaffected.
        let mut buf = [0u8; 461];
        read_exact_zero_tail(&file, &mut buf, 0).unwrap();
        assert!(buf.iter().all(|&b| b == 0xa5));
    }
}
