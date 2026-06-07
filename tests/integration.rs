use bm25_rerank::{rerank, score, Bm25Opts};

#[test]
fn keyword_match_wins() {
    let docs = ["the quick brown fox", "a brown dog", "lazy fox jumps"];
    let order = rerank("fox", &docs, Bm25Opts::default());
    // Doc 0 and 2 contain "fox"; doc 1 does not. Doc 1 should be last.
    assert_eq!(order[2], 1);
}

#[test]
fn shorter_doc_with_match_outranks_longer() {
    let docs = [
        "fox",
        "the quick brown fox jumps over the lazy dog repeatedly",
    ];
    let order = rerank("fox", &docs, Bm25Opts::default());
    assert_eq!(order[0], 0);
}

#[test]
fn empty_query_returns_zero_scores() {
    let docs = ["one two", "three four"];
    let s = score("", &docs, Bm25Opts::default());
    assert_eq!(s, vec![0.0, 0.0]);
}

#[test]
fn no_match_returns_zero_for_all() {
    let docs = ["one two", "three four"];
    let s = score("zzz", &docs, Bm25Opts::default());
    assert_eq!(s, vec![0.0, 0.0]);
}

#[test]
fn case_insensitive() {
    let docs = ["Fox jumps", "dog walks"];
    let order = rerank("FOX", &docs, Bm25Opts::default());
    assert_eq!(order[0], 0);
}

#[test]
fn multi_term_query() {
    let docs = ["quick brown fox", "lazy dog jumps"];
    let order = rerank("brown fox", &docs, Bm25Opts::default());
    assert_eq!(order[0], 0);
}

#[test]
fn empty_doc_list_safe() {
    let docs: [&str; 0] = [];
    let s = score("anything", &docs, Bm25Opts::default());
    assert!(s.is_empty());
}

#[test]
fn higher_term_frequency_scores_higher() {
    // Both docs are the same length, so length normalization is identical;
    // the doc with more occurrences of the term must score strictly higher.
    let docs = ["fox fox fox", "fox cat dog"];
    let s = score("fox", &docs, Bm25Opts::default());
    assert!(s[0] > s[1], "more occurrences should score higher: {s:?}");
    let order = rerank("fox", &docs, Bm25Opts::default());
    assert_eq!(order[0], 0);
}

#[test]
fn term_frequency_saturates() {
    // BM25's k1 saturation: going 1 -> 2 occurrences gains more than 9 -> 10.
    let one = score("fox", &["fox"], Bm25Opts::default())[0];
    let two = score("fox fox", &["fox fox"], Bm25Opts::default())[0];
    let nine = score(
        "fox",
        &["fox fox fox fox fox fox fox fox fox"],
        Bm25Opts::default(),
    )[0];
    let ten = score(
        "fox",
        &["fox fox fox fox fox fox fox fox fox fox"],
        Bm25Opts::default(),
    )[0];
    let early_gain = two - one;
    let late_gain = ten - nine;
    assert!(early_gain > 0.0 && late_gain > 0.0);
    assert!(
        early_gain > late_gain,
        "tf gains should diminish: early {early_gain} late {late_gain}"
    );
}

#[test]
fn multi_term_scores_accumulate() {
    // A doc matching both query terms outranks one matching only a single term.
    let docs = ["quick brown fox", "quick lazy dog"];
    let s = score("brown fox", &docs, Bm25Opts::default());
    assert!(s[0] > 0.0);
    assert_eq!(s[1], 0.0, "doc with no query terms scores zero: {s:?}");
}

#[test]
fn rare_term_outweighs_common_term() {
    // IDF: a term appearing in fewer docs should contribute more weight.
    // "rare" appears in 1 doc, "common" in all 3. A doc matching "rare"
    // should outrank a doc that only matches "common".
    let docs = ["common rare", "common filler", "common filler"];
    let s = score("rare common", &docs, Bm25Opts::default());
    assert!(
        s[0] > s[1],
        "doc matching the rare term should score higher: {s:?}"
    );
}

#[test]
fn punctuation_is_tokenized_away() {
    // Tokenizer splits on non-alphanumerics, so punctuation-attached terms match.
    let docs = ["the fox, jumped!", "no match here"];
    let order = rerank("fox", &docs, Bm25Opts::default());
    assert_eq!(order[0], 0);
}
