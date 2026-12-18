// Copyright 2026 Google LLC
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

//! A FUSE backend that serves nothing itself: it sends every request, in the
//! FUSE wire format, over a Unix stream socket to a FUSE server elsewhere (in
//! another VM, say, reached through vsock) and returns the server's reply as
//! it came. One request is outstanding at a time.
//!
//! The stream carries FUSE messages back to back: a request is a
//! `FuseInHeader` whose `len` covers the header and its arguments; a reply is a
//! `FuseOutHeader` whose `len` covers it and its data, with the request's
//! `unique` and a Linux errno. FORGET and BATCH_FORGET have no reply.
//!
//! The server keeps the state (node ids, file handles), so a lost connection is
//! not reopened: every request after it fails with EIO.

use std::io::{self, IoSlice, IoSliceMut, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;

use zerocopy::{FromZeros, IntoBytes};

use crate::fuse::bindings::{FuseInHeader, FuseOpcode, FuseOutHeader};
use crate::fuse::{DaxRegion, Fuse};

/// Linux's EIO (5 on every host).
const EIO: i32 = 5;

#[derive(Debug)]
pub struct Remote {
    stream: Option<UnixStream>,
}

impl Remote {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let stream = UnixStream::connect(path)?;
        Ok(Self::from_stream(stream))
    }

    pub fn from_stream(stream: UnixStream) -> Self {
        Remote {
            stream: Some(stream),
        }
    }

    fn exchange(
        stream: &mut UnixStream,
        hdr: &FuseInHeader,
        in_: &[IoSlice],
        out: &mut [IoSliceMut],
    ) -> io::Result<Option<(i32, usize)>> {
        let in_len: usize = in_.iter().map(|b| b.len()).sum();
        let len = u32::try_from(size_of::<FuseInHeader>() + in_len)
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let mut msg = Vec::with_capacity(len as usize);
        let in_hdr = FuseInHeader {
            len,
            opcode: hdr.opcode,
            unique: hdr.unique,
            nodeid: hdr.nodeid,
            uid: hdr.uid,
            gid: hdr.gid,
            pid: hdr.pid,
            total_extlen: hdr.total_extlen,
            padding: hdr.padding,
        };
        msg.extend_from_slice(in_hdr.as_bytes());
        for b in in_ {
            msg.extend_from_slice(b);
        }
        stream.write_all(&msg)?;

        if matches!(hdr.opcode, FuseOpcode::FORGET | FuseOpcode::BATCH_FORGET) {
            return Ok(None);
        }

        let mut out_hdr = FuseOutHeader::new_zeroed();
        stream.read_exact(out_hdr.as_mut_bytes())?;
        if out_hdr.unique != hdr.unique {
            return Err(io::Error::other(format!(
                "reply for request {} to request {}",
                out_hdr.unique, hdr.unique
            )));
        }
        let Some(size) = (out_hdr.len as usize).checked_sub(size_of::<FuseOutHeader>()) else {
            return Err(io::Error::other(format!("reply length {}", out_hdr.len)));
        };
        let room: usize = out.iter().map(|b| b.len()).sum();
        if size > room {
            return Err(io::Error::other(format!(
                "{:?}: reply of {size} bytes for {room}",
                hdr.opcode
            )));
        }
        let mut left = size;
        for buf in out.iter_mut() {
            if left == 0 {
                break;
            }
            let n = left.min(buf.len());
            stream.read_exact(&mut buf[..n])?;
            left -= n;
        }
        Ok(Some((-out_hdr.error, size)))
    }
}

impl Fuse for Remote {
    fn set_dax_region(&mut self, _dax_region: Box<dyn DaxRegion>) {}

    fn forward(
        &mut self,
        hdr: &FuseInHeader,
        in_: &[IoSlice],
        out: &mut [IoSliceMut],
    ) -> Option<(i32, usize)> {
        let Some(stream) = &mut self.stream else {
            return Some((EIO, 0));
        };
        match Self::exchange(stream, hdr, in_, out) {
            Ok(Some(reply)) => Some(reply),
            Ok(None) => Some((0, 0)),
            Err(e) => {
                log::error!("fuse remote: {:?}: {e}, closing", hdr.opcode);
                self.stream = None;
                Some((EIO, 0))
            }
        }
    }
}

#[cfg(test)]
#[path = "remote_test.rs"]
mod tests;
