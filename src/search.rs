//! Full-text search with inverted index.
//!
//! This module provides full-text search capabilities for log messages
//! using an inverted index. It supports:
//! - Term-based search
//! - Phrase queries
//! - Boolean operators (AND, OR, NOT)
//! - Wildcard matching
//! - Fuzzy search

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// Document ID (chunk_id, entry_index)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DocId {
    pub chunk_id: u64,
    pub entry_index: u32,
}

impl DocId {
    pub fn new(chunk_id: u64, entry_index: u32) -> Self {
        Self {
            chunk_id,
            entry_index,
        }
    }

    /// Convert to a single u64 for compact storage
    pub fn to_u64(&self) -> u64 {
        (self.chunk_id << 32) | (self.entry_index as u64)
    }

    /// Convert from a single u64
    pub fn from_u64(v: u64) -> Self {
        Self {
            chunk_id: v >> 32,
            entry_index: (v & 0xFFFFFFFF) as u32,
        }
    }
}

/// A posting in the inverted index
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Posting {
    /// Document ID
    pub doc_id: DocId,
    /// Term frequency in this document
    pub term_freq: u32,
    /// Positions of the term in the document
    pub positions: Vec<u32>,
}

/// Postings list for a term
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PostingsList {
    /// Document frequency (number of docs containing this term)
    pub doc_freq: u32,
    /// Individual postings
    pub postings: Vec<Posting>,
}

impl PostingsList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, doc_id: DocId, positions: Vec<u32>) {
        self.doc_freq += 1;
        self.postings.push(Posting {
            doc_id,
            term_freq: positions.len() as u32,
            positions,
        });
    }

    /// Get all document IDs
    pub fn doc_ids(&self) -> impl Iterator<Item = DocId> + '_ {
        self.postings.iter().map(|p| p.doc_id)
    }

    /// Intersect with another postings list
    pub fn intersect(&self, other: &PostingsList) -> PostingsList {
        let other_docs: HashSet<_> = other.doc_ids().collect();

        let postings: Vec<_> = self
            .postings
            .iter()
            .filter(|p| other_docs.contains(&p.doc_id))
            .cloned()
            .collect();

        PostingsList {
            doc_freq: postings.len() as u32,
            postings,
        }
    }

    /// Union with another postings list
    pub fn union(&self, other: &PostingsList) -> PostingsList {
        let mut doc_map: HashMap<DocId, Posting> = HashMap::new();

        for posting in &self.postings {
            doc_map.insert(posting.doc_id, posting.clone());
        }

        for posting in &other.postings {
            doc_map
                .entry(posting.doc_id)
                .and_modify(|p| {
                    p.term_freq += posting.term_freq;
                    p.positions.extend(&posting.positions);
                })
                .or_insert_with(|| posting.clone());
        }

        let postings: Vec<_> = doc_map.into_values().collect();

        PostingsList {
            doc_freq: postings.len() as u32,
            postings,
        }
    }

    /// Subtract another postings list
    pub fn subtract(&self, other: &PostingsList) -> PostingsList {
        let other_docs: HashSet<_> = other.doc_ids().collect();

        let postings: Vec<_> = self
            .postings
            .iter()
            .filter(|p| !other_docs.contains(&p.doc_id))
            .cloned()
            .collect();

        PostingsList {
            doc_freq: postings.len() as u32,
            postings,
        }
    }
}

/// Simple tokenizer
pub struct Tokenizer;

impl Tokenizer {
    /// Tokenize text into terms
    pub fn tokenize(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty() && s.len() > 1)
            .map(|s| s.to_string())
            .collect()
    }

    /// Tokenize with positions
    pub fn tokenize_with_positions(text: &str) -> Vec<(String, u32)> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .enumerate()
            .filter(|(_, s)| !s.is_empty() && s.len() > 1)
            .map(|(i, s)| (s.to_string(), i as u32))
            .collect()
    }
}

/// The inverted index
pub struct InvertedIndex {
    /// Term -> Postings list
    index: RwLock<BTreeMap<String, PostingsList>>,
    /// Total number of documents
    doc_count: RwLock<u64>,
    /// Document lengths for normalization
    doc_lengths: RwLock<HashMap<DocId, u32>>,
    /// Average document length
    avg_doc_length: RwLock<f64>,
}

impl InvertedIndex {
    /// Create a new inverted index
    pub fn new() -> Self {
        Self {
            index: RwLock::new(BTreeMap::new()),
            doc_count: RwLock::new(0),
            doc_lengths: RwLock::new(HashMap::new()),
            avg_doc_length: RwLock::new(0.0),
        }
    }

    /// Index a document
    pub fn index_document(&self, doc_id: DocId, text: &str) {
        let tokens = Tokenizer::tokenize_with_positions(text);
        if tokens.is_empty() {
            return;
        }

        // Group by term
        let mut term_positions: HashMap<String, Vec<u32>> = HashMap::new();
        for (term, pos) in tokens {
            term_positions.entry(term).or_default().push(pos);
        }

        // Update index
        let mut index = self.index.write();
        for (term, positions) in term_positions {
            let postings = index.entry(term).or_insert_with(PostingsList::new);
            postings.add(doc_id, positions);
        }

        // Update doc count and length
        let doc_length = text.split_whitespace().count() as u32;
        self.doc_lengths.write().insert(doc_id, doc_length);

        let mut doc_count = self.doc_count.write();
        *doc_count += 1;

        // Update average doc length
        let total_length: u32 = self.doc_lengths.read().values().sum();
        *self.avg_doc_length.write() = total_length as f64 / *doc_count as f64;
    }

    /// Index multiple documents (batch)
    pub fn index_batch(&self, docs: &[(DocId, &str)]) {
        for (doc_id, text) in docs {
            self.index_document(*doc_id, text);
        }
    }

    /// Search for a single term
    pub fn search_term(&self, term: &str) -> PostingsList {
        let normalized = term.to_lowercase();
        self.index
            .read()
            .get(&normalized)
            .cloned()
            .unwrap_or_default()
    }

    /// Search with wildcard (prefix matching)
    pub fn search_prefix(&self, prefix: &str) -> PostingsList {
        let normalized = prefix.to_lowercase();
        let index = self.index.read();

        let mut result = PostingsList::new();

        for (term, postings) in index.range(normalized.clone()..) {
            if term.starts_with(&normalized) {
                result = result.union(postings);
            } else {
                break;
            }
        }

        result
    }

    /// Search for a phrase (terms must appear in sequence)
    pub fn search_phrase(&self, phrase: &str) -> PostingsList {
        let terms = Tokenizer::tokenize(phrase);
        if terms.is_empty() {
            return PostingsList::new();
        }

        if terms.len() == 1 {
            return self.search_term(&terms[0]);
        }

        // Get postings for each term
        let term_postings: Vec<PostingsList> =
            terms.iter().map(|t| self.search_term(t)).collect();

        // Find documents containing all terms
        let mut candidates = term_postings[0].clone();
        for postings in &term_postings[1..] {
            candidates = candidates.intersect(postings);
        }

        // Check for phrase match (consecutive positions)
        let mut result = PostingsList::new();

        for doc in candidates.doc_ids() {
            // Get positions for each term in this doc
            let mut term_positions: Vec<&[u32]> = Vec::new();

            for postings in &term_postings {
                if let Some(posting) = postings.postings.iter().find(|p| p.doc_id == doc) {
                    term_positions.push(&posting.positions);
                } else {
                    term_positions.clear();
                    break;
                }
            }

            if term_positions.is_empty() {
                continue;
            }

            // Check for consecutive positions
            for &start_pos in term_positions[0] {
                let mut matches = true;
                for (i, positions) in term_positions.iter().enumerate().skip(1) {
                    let expected_pos = start_pos + i as u32;
                    if !positions.contains(&expected_pos) {
                        matches = false;
                        break;
                    }
                }

                if matches {
                    result.add(doc, vec![start_pos]);
                    break;
                }
            }
        }

        result
    }

    /// Execute a query
    pub fn search(&self, query: &Query) -> Vec<SearchResult> {
        let postings = self.execute_query(query);
        self.rank_results(&postings, query)
    }

    fn execute_query(&self, query: &Query) -> PostingsList {
        match query {
            Query::Term(term) => self.search_term(term),
            Query::Prefix(prefix) => self.search_prefix(prefix),
            Query::Phrase(phrase) => self.search_phrase(phrase),
            Query::And(queries) => {
                let mut result = self.execute_query(&queries[0]);
                for q in &queries[1..] {
                    result = result.intersect(&self.execute_query(q));
                }
                result
            }
            Query::Or(queries) => {
                let mut result = PostingsList::new();
                for q in queries {
                    result = result.union(&self.execute_query(q));
                }
                result
            }
            Query::Not(inner) => {
                // NOT requires a universe of all docs
                // For simplicity, we just return empty (NOT should be used with AND)
                PostingsList::new()
            }
            Query::AndNot(include, exclude) => {
                let include_results = self.execute_query(include);
                let exclude_results = self.execute_query(exclude);
                include_results.subtract(&exclude_results)
            }
        }
    }

    fn rank_results(&self, postings: &PostingsList, query: &Query) -> Vec<SearchResult> {
        let doc_count = *self.doc_count.read() as f64;
        let avg_doc_length = *self.avg_doc_length.read();
        let doc_lengths = self.doc_lengths.read();

        let mut results: Vec<SearchResult> = postings
            .postings
            .iter()
            .map(|posting| {
                // BM25 scoring
                let doc_length = doc_lengths.get(&posting.doc_id).copied().unwrap_or(1) as f64;
                let tf = posting.term_freq as f64;
                let df = postings.doc_freq as f64;

                // BM25 parameters
                let k1 = 1.2;
                let b = 0.75;

                // IDF component
                let idf = ((doc_count - df + 0.5) / (df + 0.5) + 1.0).ln();

                // TF component with length normalization
                let tf_component =
                    (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_length / avg_doc_length)));

                let score = idf * tf_component;

                SearchResult {
                    doc_id: posting.doc_id,
                    score,
                    highlights: Vec::new(),
                }
            })
            .collect();

        // Sort by score descending
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        results
    }

    /// Get term count
    pub fn term_count(&self) -> usize {
        self.index.read().len()
    }

    /// Get document count
    pub fn doc_count(&self) -> u64 {
        *self.doc_count.read()
    }

    /// Get all terms (for debugging)
    pub fn terms(&self) -> Vec<String> {
        self.index.read().keys().cloned().collect()
    }

    /// Clear the index
    pub fn clear(&self) {
        self.index.write().clear();
        *self.doc_count.write() = 0;
        self.doc_lengths.write().clear();
        *self.avg_doc_length.write() = 0.0;
    }
}

impl Default for InvertedIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// Query types
#[derive(Debug, Clone)]
pub enum Query {
    /// Single term query
    Term(String),
    /// Prefix/wildcard query
    Prefix(String),
    /// Phrase query (exact sequence)
    Phrase(String),
    /// AND of multiple queries
    And(Vec<Query>),
    /// OR of multiple queries
    Or(Vec<Query>),
    /// NOT query (excludes matching docs)
    Not(Box<Query>),
    /// AND NOT (include first, exclude second)
    AndNot(Box<Query>, Box<Query>),
}

impl Query {
    /// Parse a query string
    pub fn parse(query_str: &str) -> Self {
        let query_str = query_str.trim();

        // Check for quoted phrase
        if query_str.starts_with('"') && query_str.ends_with('"') {
            return Query::Phrase(query_str[1..query_str.len() - 1].to_string());
        }

        // Check for prefix query
        if query_str.ends_with('*') {
            return Query::Prefix(query_str[..query_str.len() - 1].to_string());
        }

        // Split by spaces and build query
        let parts: Vec<&str> = query_str.split_whitespace().collect();

        if parts.is_empty() {
            return Query::Term(String::new());
        }

        if parts.len() == 1 {
            return Query::Term(parts[0].to_lowercase());
        }

        // Check for operators
        let mut queries = Vec::new();
        let mut current_op = "AND";
        let mut negate_next = false;

        for part in parts {
            match part.to_uppercase().as_str() {
                "AND" => current_op = "AND",
                "OR" => current_op = "OR",
                "NOT" => negate_next = true,
                _ => {
                    let mut q = if part.ends_with('*') {
                        Query::Prefix(part[..part.len() - 1].to_lowercase())
                    } else {
                        Query::Term(part.to_lowercase())
                    };

                    if negate_next {
                        q = Query::Not(Box::new(q));
                        negate_next = false;
                    }

                    queries.push(q);
                }
            }
        }

        if queries.len() == 1 {
            return queries.pop().unwrap();
        }

        match current_op {
            "OR" => Query::Or(queries),
            _ => Query::And(queries),
        }
    }
}

/// Search result
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Document ID
    pub doc_id: DocId,
    /// Relevance score
    pub score: f64,
    /// Highlighted snippets
    pub highlights: Vec<String>,
}

/// Full-text search engine
pub struct SearchEngine {
    /// The inverted index
    index: Arc<InvertedIndex>,
}

impl SearchEngine {
    /// Create a new search engine
    pub fn new() -> Self {
        Self {
            index: Arc::new(InvertedIndex::new()),
        }
    }

    /// Get the index
    pub fn index(&self) -> &InvertedIndex {
        &self.index
    }

    /// Index a log message
    pub fn index_log(&self, chunk_id: u64, entry_index: u32, message: &str) {
        let doc_id = DocId::new(chunk_id, entry_index);
        self.index.index_document(doc_id, message);
    }

    /// Search for logs
    pub fn search(&self, query_str: &str, limit: usize) -> Vec<SearchResult> {
        let query = Query::parse(query_str);
        let mut results = self.index.search(&query);
        results.truncate(limit);
        results
    }

    /// Search with a parsed query
    pub fn search_query(&self, query: &Query, limit: usize) -> Vec<SearchResult> {
        let mut results = self.index.search(query);
        results.truncate(limit);
        results
    }

    /// Get statistics
    pub fn stats(&self) -> SearchStats {
        SearchStats {
            term_count: self.index.term_count(),
            doc_count: self.index.doc_count(),
        }
    }
}

impl Default for SearchEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Search statistics
#[derive(Debug, Clone)]
pub struct SearchStats {
    pub term_count: usize,
    pub doc_count: u64,
}

/// Fuzzy matching support using Levenshtein distance
pub struct FuzzyMatcher;

impl FuzzyMatcher {
    /// Calculate Levenshtein distance between two strings
    pub fn levenshtein(a: &str, b: &str) -> usize {
        let a_len = a.chars().count();
        let b_len = b.chars().count();

        if a_len == 0 {
            return b_len;
        }
        if b_len == 0 {
            return a_len;
        }

        let mut matrix = vec![vec![0; b_len + 1]; a_len + 1];

        for i in 0..=a_len {
            matrix[i][0] = i;
        }
        for j in 0..=b_len {
            matrix[0][j] = j;
        }

        let a_chars: Vec<char> = a.chars().collect();
        let b_chars: Vec<char> = b.chars().collect();

        for i in 1..=a_len {
            for j in 1..=b_len {
                let cost = if a_chars[i - 1] == b_chars[j - 1] {
                    0
                } else {
                    1
                };

                matrix[i][j] = (matrix[i - 1][j] + 1)
                    .min(matrix[i][j - 1] + 1)
                    .min(matrix[i - 1][j - 1] + cost);
            }
        }

        matrix[a_len][b_len]
    }

    /// Find fuzzy matches in a set of terms
    pub fn find_matches(query: &str, terms: &[String], max_distance: usize) -> Vec<String> {
        let query_lower = query.to_lowercase();

        terms
            .iter()
            .filter(|term| Self::levenshtein(&query_lower, term) <= max_distance)
            .cloned()
            .collect()
    }
}

/// N-gram index for fuzzy search
pub struct NGramIndex {
    /// N-gram to terms mapping
    ngrams: RwLock<HashMap<String, HashSet<String>>>,
    /// N-gram size
    n: usize,
}

impl NGramIndex {
    /// Create a new N-gram index
    pub fn new(n: usize) -> Self {
        Self {
            ngrams: RwLock::new(HashMap::new()),
            n,
        }
    }

    /// Generate N-grams for a term
    pub fn generate_ngrams(&self, term: &str) -> Vec<String> {
        let padded = format!("{}{}{}", " ".repeat(self.n - 1), term, " ".repeat(self.n - 1));
        let chars: Vec<char> = padded.chars().collect();

        (0..=chars.len() - self.n)
            .map(|i| chars[i..i + self.n].iter().collect())
            .collect()
    }

    /// Add a term to the index
    pub fn add_term(&self, term: &str) {
        let term_lower = term.to_lowercase();
        let ngrams = self.generate_ngrams(&term_lower);

        let mut index = self.ngrams.write();
        for ngram in ngrams {
            index
                .entry(ngram)
                .or_insert_with(HashSet::new)
                .insert(term_lower.clone());
        }
    }

    /// Find similar terms
    pub fn find_similar(&self, query: &str, threshold: f64) -> Vec<String> {
        let query_lower = query.to_lowercase();
        let query_ngrams: HashSet<String> = self.generate_ngrams(&query_lower).into_iter().collect();

        if query_ngrams.is_empty() {
            return Vec::new();
        }

        // Find candidate terms
        let mut candidates: HashMap<String, usize> = HashMap::new();
        let index = self.ngrams.read();

        for ngram in &query_ngrams {
            if let Some(terms) = index.get(ngram) {
                for term in terms {
                    *candidates.entry(term.clone()).or_insert(0) += 1;
                }
            }
        }

        // Filter by Jaccard similarity
        candidates
            .into_iter()
            .filter_map(|(term, common)| {
                let term_ngrams: HashSet<String> =
                    self.generate_ngrams(&term).into_iter().collect();
                let union_size = query_ngrams.len() + term_ngrams.len() - common;
                let similarity = common as f64 / union_size as f64;

                if similarity >= threshold {
                    Some(term)
                } else {
                    None
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer() {
        let tokens = Tokenizer::tokenize("Hello, World! This is a test.");
        assert!(tokens.contains(&"hello".to_string()));
        assert!(tokens.contains(&"world".to_string()));
        assert!(tokens.contains(&"test".to_string()));
        // Single char words should be filtered
        assert!(!tokens.contains(&"a".to_string()));
    }

    #[test]
    fn test_tokenizer_with_positions() {
        let tokens = Tokenizer::tokenize_with_positions("hello world test");
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[0], ("hello".to_string(), 0));
        assert_eq!(tokens[1], ("world".to_string(), 1));
        assert_eq!(tokens[2], ("test".to_string(), 2));
    }

    #[test]
    fn test_inverted_index_basic() {
        let index = InvertedIndex::new();

        let doc1 = DocId::new(1, 0);
        let doc2 = DocId::new(1, 1);
        let doc3 = DocId::new(2, 0);

        index.index_document(doc1, "error in database connection");
        index.index_document(doc2, "warning: database slow");
        index.index_document(doc3, "info: request completed");

        // Search for "database"
        let results = index.search_term("database");
        assert_eq!(results.doc_freq, 2);

        // Search for "error"
        let results = index.search_term("error");
        assert_eq!(results.doc_freq, 1);
    }

    #[test]
    fn test_inverted_index_prefix() {
        let index = InvertedIndex::new();

        index.index_document(DocId::new(1, 0), "database connection error");
        index.index_document(DocId::new(1, 1), "data processing complete");
        index.index_document(DocId::new(1, 2), "other message");

        // Search for "data*"
        let results = index.search_prefix("data");
        assert_eq!(results.doc_freq, 2); // "database" and "data"
    }

    #[test]
    fn test_inverted_index_phrase() {
        let index = InvertedIndex::new();

        index.index_document(DocId::new(1, 0), "database connection error");
        index.index_document(DocId::new(1, 1), "connection database mixed up");
        index.index_document(DocId::new(1, 2), "other database connection here");

        // Search for exact phrase
        let results = index.search_phrase("database connection");
        assert_eq!(results.doc_freq, 2); // doc 0 and doc 2
    }

    #[test]
    fn test_query_parsing() {
        let q = Query::parse("error");
        assert!(matches!(q, Query::Term(_)));

        let q = Query::parse("\"database connection\"");
        assert!(matches!(q, Query::Phrase(_)));

        let q = Query::parse("data*");
        assert!(matches!(q, Query::Prefix(_)));

        let q = Query::parse("error warning");
        assert!(matches!(q, Query::And(_)));
    }

    #[test]
    fn test_search_engine() {
        let engine = SearchEngine::new();

        engine.index_log(1, 0, "error: database connection failed");
        engine.index_log(1, 1, "warning: slow query detected");
        engine.index_log(1, 2, "info: server started successfully");
        engine.index_log(1, 3, "error: authentication failed for user");

        let results = engine.search("error", 10);
        assert_eq!(results.len(), 2);

        let results = engine.search("database", 10);
        assert_eq!(results.len(), 1);

        let stats = engine.stats();
        assert_eq!(stats.doc_count, 4);
    }

    #[test]
    fn test_levenshtein() {
        assert_eq!(FuzzyMatcher::levenshtein("hello", "hello"), 0);
        assert_eq!(FuzzyMatcher::levenshtein("hello", "hallo"), 1);
        assert_eq!(FuzzyMatcher::levenshtein("hello", "hi"), 4);
        assert_eq!(FuzzyMatcher::levenshtein("", "test"), 4);
        assert_eq!(FuzzyMatcher::levenshtein("test", ""), 4);
    }

    #[test]
    fn test_fuzzy_matches() {
        let terms = vec![
            "error".to_string(),
            "errors".to_string(),
            "warning".to_string(),
            "errer".to_string(),
        ];

        let matches = FuzzyMatcher::find_matches("error", &terms, 1);
        assert!(matches.contains(&"error".to_string()));
        assert!(matches.contains(&"errors".to_string()));
        assert!(matches.contains(&"errer".to_string()));
        assert!(!matches.contains(&"warning".to_string()));
    }

    #[test]
    fn test_ngram_index() {
        let index = NGramIndex::new(3);

        index.add_term("database");
        index.add_term("datastore");
        index.add_term("something");

        let similar = index.find_similar("database", 0.3);
        assert!(similar.contains(&"database".to_string()));
        assert!(similar.contains(&"datastore".to_string()));
        assert!(!similar.contains(&"something".to_string()));
    }

    #[test]
    fn test_postings_list_operations() {
        let mut list1 = PostingsList::new();
        list1.add(DocId::new(1, 0), vec![0]);
        list1.add(DocId::new(1, 1), vec![0]);
        list1.add(DocId::new(1, 2), vec![0]);

        let mut list2 = PostingsList::new();
        list2.add(DocId::new(1, 1), vec![0]);
        list2.add(DocId::new(1, 2), vec![0]);
        list2.add(DocId::new(1, 3), vec![0]);

        // Intersection
        let intersection = list1.intersect(&list2);
        assert_eq!(intersection.doc_freq, 2);

        // Union
        let union = list1.union(&list2);
        assert_eq!(union.doc_freq, 4);

        // Subtraction
        let diff = list1.subtract(&list2);
        assert_eq!(diff.doc_freq, 1);
    }

    #[test]
    fn test_doc_id() {
        let doc = DocId::new(12345, 67890);
        let packed = doc.to_u64();
        let unpacked = DocId::from_u64(packed);

        assert_eq!(unpacked.chunk_id, 12345);
        assert_eq!(unpacked.entry_index, 67890);
    }

    #[test]
    fn test_bm25_ranking() {
        let index = InvertedIndex::new();

        // Document with more term occurrences should rank higher
        index.index_document(DocId::new(1, 0), "error error error");
        index.index_document(DocId::new(1, 1), "error");
        index.index_document(DocId::new(1, 2), "other message");

        let results = index.search(&Query::Term("error".to_string()));
        assert_eq!(results.len(), 2);
        // Doc with 3 occurrences should rank higher
        assert!(results[0].score >= results[1].score);
    }
}
