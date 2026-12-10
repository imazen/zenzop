#![no_main]

mod roundtrip_check;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: roundtrip_check::Input| {
    roundtrip_check::check(&input);
});
