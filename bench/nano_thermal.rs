//! macOS: rustc -O --edition=2021 bench/nano_thermal.rs -o "$TMPDIR/nano_thermal"
//! Run directly for the gate (0 = allow), or compile with --test for parity checks.
use std::process::ExitCode;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPMGetThermalWarningLevel(level: *mut u32) -> i32;
}

// IOReturn.h: iokit_common_err(0x2f0). Only this branch in pmset prints
// "No thermal warning". Success prints a recorded level, even for zero.
const NOT_FOUND: i32 = 0xe00002f0_u32 as i32;

fn allowed(status: i32) -> bool {
    status == NOT_FOUND
}

fn sample() -> (i32, u32) {
    let mut level = u32::MAX;
    // SAFETY: IOPMLib.h specifies a writable uint32_t out parameter.
    let status = unsafe { IOPMGetThermalWarningLevel(&mut level) };
    (status, level)
}

fn main() -> ExitCode {
    let (status, level) = sample();
    if allowed(status) {
        println!("Note: No thermal warning level has been recorded");
        return ExitCode::SUCCESS;
    }
    if status == 0 {
        eprintln!("Thermal Warning Level = {level}");
    } else {
        eprintln!("IOPMGetThermalWarningLevel failed: {status:#010x}");
    }
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{process::Command, time::Instant};

    #[test]
    fn fail_closed() {
        assert!(allowed(0xe00002f0_u32 as i32));
        for status in [0, -1, 1, NOT_FOUND - 1, NOT_FOUND + 1, 0x2f0] {
            assert!(!allowed(status));
        }
    }

    #[test]
    fn live_parity() {
        let start = Instant::now();
        let mut native = std::time::Duration::ZERO;
        for _ in 0..20 {
            let t = Instant::now();
            let (status, level) = sample();
            native += t.elapsed();
            let out = Command::new("/usr/bin/pmset")
                .args(["-g", "therm"])
                .output()
                .unwrap();
            assert!(out.status.success());
            let text = String::from_utf8(out.stdout).unwrap();
            assert_eq!(
                allowed(status),
                text.contains("No thermal warning"),
                "status={status:#010x} level={level} pmset={text}"
            );
        }
        eprintln!(
            "20 pairs: native={native:?}, rest including pmset={:?}",
            start.elapsed() - native
        );
    }
}
