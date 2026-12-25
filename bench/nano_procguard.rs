//! Darwin-only experiment: bash bench/nano_procguard.sh [iterations]
use std::{collections::BTreeMap, os::unix::process::CommandExt, process::Command, time::Instant};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    pid: i32,
    uid: u32,
}
extern "C" {
    fn snapshot(out: *mut Entry, cap: usize) -> i32;
    fn rss_kib(pid: i32) -> i64;
    fn args(pid: i32, buf: *mut u8, n: usize) -> usize;
    fn geteuid() -> u32;
}
const LIMIT: u64 = 8 * 1024 * 1024;
type Rows = BTreeMap<u32, (bool, bool)>;
fn named(s: &str) -> bool {
    matches!(
        s.trim().rsplit('/').next(),
        Some("mlx-asm" | "mlx-asm-nano" | "llama-server")
    )
}
fn blocked(rows: &Rows, owned: Option<u32>) -> bool {
    rows.iter()
        .any(|(&pid, &(big, name))| Some(pid) != owned && (big || name))
}
fn ps() -> Option<Rows> {
    let o = Command::new("/bin/ps")
        .args(["-axo", "pid,rss,comm"])
        .env_remove("MLXASM_API_KEY")
        .env_remove("OMLX_API_KEY")
        .output()
        .ok()?;
    if !o.status.success() {
        return None;
    }
    let mut rows = Rows::new();
    for line in String::from_utf8_lossy(&o.stdout).lines().skip(1) {
        let (pid, rest) = line.trim().split_once(char::is_whitespace)?;
        let (rss, exe) = rest.trim_start().split_once(char::is_whitespace)?;
        if rows
            .insert(
                pid.parse().ok()?,
                (rss.parse::<u64>().unwrap_or(u64::MAX) > LIMIT, named(exe)),
            )
            .is_some()
        {
            return None;
        }
    }
    (!rows.is_empty()).then_some(rows)
}
// KERN_PROCARGS2: argc, executable path, NUL padding, argv[0], ...
fn comm(buf: &[u8]) -> Option<bool> {
    if i32::from_ne_bytes(buf.get(..4)?.try_into().ok()?) <= 0 {
        return None;
    }
    let b = &buf[4..];
    let b = &b[b.iter().position(|&c| c == 0)?..];
    let b = &b[b.iter().position(|&c| c != 0)?..];
    let s = std::str::from_utf8(&b[..b.iter().position(|&c| c == 0)?]).ok()?;
    (!s.chars().any(char::is_control)).then(|| named(s))
}
#[derive(Default)]
struct Scan {
    rows: Rows,
    total: usize,
    foreign: usize,
    unknown: usize,
    foreign_unknown: usize,
    missing_rss: usize,
    missing_comm: usize,
    complete: bool,
}
fn scan(exhaustive: bool) -> Scan {
    let mut s = Scan::default();
    let mut entries = vec![Entry::default(); 4096];
    let mut buf = vec![0u8; 1024 * 1024];
    let uid = unsafe { geteuid() };
    let n = unsafe { snapshot(entries.as_mut_ptr(), entries.len()) };
    if n <= 0 {
        return s;
    }
    for &Entry { pid, uid: owner } in &entries[..n as usize] {
        if pid == 0 {
            continue;
        } // kernel_task excluded by ps -ax
        if pid < 0 {
            return s;
        }
        s.total += 1;
        s.foreign += (owner != uid) as usize;
        let rss = unsafe { rss_kib(pid) };
        let len = unsafe { args(pid, buf.as_mut_ptr(), buf.len()) };
        let name = buf.get(..len).and_then(comm);
        if rss < 0 || name.is_none() {
            s.missing_rss += (rss < 0) as usize;
            s.missing_comm += name.is_none() as usize;
            s.unknown += 1;
            s.foreign_unknown += (owner != uid) as usize;
            if !exhaustive {
                return s;
            }
            continue;
        }
        if s.rows
            .insert(pid as u32, (rss as u64 > LIMIT, name.unwrap()))
            .is_some()
        {
            return s;
        }
    }
    s.complete =
        s.unknown == 0 && s.rows.contains_key(&1) && s.rows.contains_key(&std::process::id());
    s
}
fn guard(owned: Option<u32>) -> (bool, bool) {
    let s = scan(false);
    if s.complete {
        (blocked(&s.rows, owned), false)
    } else {
        (ps().is_none_or(|r| blocked(&r, owned)), true)
    }
}
fn main() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!(n > 0);
    let mut fixtures = Vec::new();
    for name in [
        "mlx-asm",
        "/tmp/a b/mlx-asm-nano",
        "llama-server",
        "llama-server2",
    ] {
        fixtures.push(
            Command::new("/bin/sleep")
                .arg0(name)
                .arg("30")
                .spawn()
                .unwrap(),
        );
    }
    let a = ps().expect("ps before");
    let s = scan(true);
    let b = ps().expect("ps after");
    let ids: Vec<_> = fixtures.iter().map(|p| p.id()).collect();
    for mut p in fixtures {
        let _ = p.kill();
        let _ = p.wait();
    }
    for (i, pid) in ids.iter().enumerate() {
        let row = (false, i < 3);
        assert_eq!(a[pid], row);
        assert_eq!(b[pid], row);
        if let Some(r) = s.rows.get(pid) {
            assert_eq!(*r, row)
        }
        let one = Rows::from([(*pid, row)]);
        assert_eq!(blocked(&one, None), i < 3);
        assert!(!blocked(&one, Some(*pid)));
    }
    let stable: Rows = a.into_iter().filter(|(p, r)| b.get(p) == Some(r)).collect();
    let mut missing = 0;
    let mut mismatch = 0;
    for (p, r) in &stable {
        match s.rows.get(p) {
            None => missing += 1,
            Some(v) if v != r => mismatch += 1,
            _ => (),
        }
    }
    println!("native={} other_uid={} unknown={} unknown_other_uid={} missing_rss={} missing_comm={} complete={}",s.total,s.foreign,s.unknown,s.foreign_unknown,s.missing_rss,s.missing_comm,s.complete);
    println!(
        "stable_ps={} unverified={} predicate_mismatch={} verified_fixtures={}/4",
        stable.len(),
        missing,
        mismatch,
        ids.iter().filter(|p| s.rows.contains_key(p)).count()
    );
    assert!(!s.complete || missing == 0);
    assert_eq!(mismatch, 0);
    let mut times = [vec![], vec![], vec![]];
    let mut fallback = 0;
    let mut differences = 0;
    for i in 0..n {
        let mut verdict = [false; 2];
        for j in 0..3 {
            let k = (i + j) % 3;
            let start = Instant::now();
            match k {
                0 => verdict[0] = blocked(&ps().expect("ps"), None),
                1 => {
                    std::hint::black_box(scan(true));
                }
                _ => {
                    let (v, f) = guard(None);
                    verdict[1] = v;
                    fallback += f as usize;
                }
            }
            times[k].push(start.elapsed().as_secs_f64() * 1000.);
        }
        differences += (verdict[0] != verdict[1]) as usize;
    }
    for (name, t) in ["ps", "native exhaustive", "guard"].iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        println!(
            "{name}: median {:.3} ms p95 {:.3} ms",
            t[n / 2],
            t[(95 * n).div_ceil(100) - 1]
        );
    }
    println!("fallback={fallback}/{n} decision_differences={differences}");
    assert_eq!(differences, 0);
}
