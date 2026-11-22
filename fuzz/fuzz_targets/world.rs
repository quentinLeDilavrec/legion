#![no_main]

use legion_fuzz::Input;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: Input| legion_fuzz::run(input));
