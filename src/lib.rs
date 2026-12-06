pub mod law;
pub mod lexis;
pub mod prior;
pub mod unit;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_causation() {
        let genesis = prior::Prior::genesis();
        let cause = |s: &[u8]| law::explain(&genesis, s).map(|l| l.cause);
        assert_eq!(cause(b"ababab"), Some(b"ab".to_vec()));
        assert_eq!(cause(b"abcdef"), Some(b"a".to_vec()));
        assert_eq!(cause(b"abccba"), Some(b"abc".to_vec()));
        assert_eq!(cause(b"abdgk"), Some(b"a".to_vec()));
        assert_eq!(cause(b"a=1;b=2;c=3;d="), Some(b"4".to_vec()));
        assert_eq!(unit::richest(b"ababaXababab"), Some(b"ab".to_vec()));
    }
}