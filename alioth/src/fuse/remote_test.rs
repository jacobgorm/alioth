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

use std::io::{IoSlice, IoSliceMut, Read, Write};
use std::os::unix::net::UnixStream;
use std::thread;

use zerocopy::{FromZeros, IntoBytes};

use crate::fuse::Fuse;
use crate::fuse::bindings::{FuseInHeader, FuseOpcode, FuseOutHeader};
use crate::fuse::remote::Remote;

fn hdr(opcode: FuseOpcode, unique: u64) -> FuseInHeader {
    FuseInHeader {
        len: 0,
        opcode,
        unique,
        nodeid: 1,
        uid: 1000,
        gid: 1000,
        pid: 7,
        total_extlen: 0,
        padding: 0,
    }
}

fn read_request(s: &mut UnixStream) -> (FuseInHeader, Vec<u8>) {
    let mut h = FuseInHeader::new_zeroed();
    s.read_exact(h.as_mut_bytes()).unwrap();
    let mut body = vec![0; h.len as usize - size_of::<FuseInHeader>()];
    s.read_exact(&mut body).unwrap();
    (h, body)
}

fn reply(s: &mut UnixStream, unique: u64, error: i32, data: &[u8]) {
    let h = FuseOutHeader {
        len: (size_of::<FuseOutHeader>() + data.len()) as u32,
        error,
        unique,
    };
    s.write_all(h.as_bytes()).unwrap();
    s.write_all(data).unwrap();
}

#[test]
fn forward_test() {
    let (ours, mut theirs) = UnixStream::pair().unwrap();
    let server = thread::spawn(move || {
        // A lookup, split over two slices, answered with data.
        let (h, body) = read_request(&mut theirs);
        assert_eq!(h.opcode, FuseOpcode::LOOKUP);
        assert_eq!((h.unique, h.uid, h.pid), (1, 1000, 7));
        assert_eq!(body, b"name\0");
        reply(&mut theirs, 1, 0, b"0123456789");
        // A forget has no reply.
        let (h, _) = read_request(&mut theirs);
        assert_eq!(h.opcode, FuseOpcode::FORGET);
        // An error comes back as the server's errno.
        let (h, _) = read_request(&mut theirs);
        reply(&mut theirs, h.unique, -38, &[]);
        // A reply to another request ends the connection.
        let (h, _) = read_request(&mut theirs);
        reply(&mut theirs, h.unique + 1, 0, &[]);
    });

    let mut remote = Remote::from_stream(ours);
    let (mut a, mut b) = ([0u8; 4], [0u8; 8]);
    let mut out = [IoSliceMut::new(&mut a), IoSliceMut::new(&mut b)];
    let ret = remote.forward(
        &hdr(FuseOpcode::LOOKUP, 1),
        &[IoSlice::new(b"na"), IoSlice::new(b"me\0")],
        &mut out,
    );
    assert_eq!(ret, Some((0, 10)));
    assert_eq!((&a, &b[..6]), (b"0123", &b"456789"[..]));

    let ret = remote.forward(
        &hdr(FuseOpcode::FORGET, 2),
        &[IoSlice::new(&[0; 8])],
        &mut [],
    );
    assert_eq!(ret, Some((0, 0)));

    let ret = remote.forward(&hdr(FuseOpcode::GETXATTR, 3), &[], &mut []);
    assert_eq!(ret, Some((38, 0)));

    let ret = remote.forward(&hdr(FuseOpcode::STATFS, 4), &[], &mut []);
    assert_eq!(ret, Some((5, 0)));
    server.join().unwrap();
    // ... and every request after it fails without being sent.
    let ret = remote.forward(&hdr(FuseOpcode::STATFS, 5), &[], &mut []);
    assert_eq!(ret, Some((5, 0)));
}

#[test]
fn reply_too_large_test() {
    let (ours, mut theirs) = UnixStream::pair().unwrap();
    let server = thread::spawn(move || {
        let (h, _) = read_request(&mut theirs);
        reply(&mut theirs, h.unique, 0, &[0; 16]);
    });
    let mut remote = Remote::from_stream(ours);
    let mut buf = [0u8; 8];
    let ret = remote.forward(
        &hdr(FuseOpcode::READ, 1),
        &[],
        &mut [IoSliceMut::new(&mut buf)],
    );
    assert_eq!(ret, Some((5, 0)));
    server.join().unwrap();
}
