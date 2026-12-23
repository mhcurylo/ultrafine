pub(crate) mod bitset;
pub(crate) mod cow_vec;

/// `n` proptest cases, or `PROPTEST_CASES`.
#[cfg(test)]
pub(crate) fn proptest_cases(n: u32) -> proptest::prelude::ProptestConfig {
    let mut c = proptest::prelude::ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        c.cases = n;
    }
    c
}
