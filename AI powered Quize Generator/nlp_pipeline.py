"""
NLP Pipeline Module
Handles text preprocessing, tokenization, POS tagging, and keyword extraction using NLTK
"""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.tag import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.chunk import ne_chunk
from nltk.chunk.regexp import RegexpParser
from typing import List, Dict, Tuple
import string

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('chunkers/maxent_ne_chunker')
except LookupError:
    nltk.download('maxent_ne_chunker', quiet=True)

try:
    nltk.data.find('corpora/words')
except LookupError:
    nltk.download('words', quiet=True)


class NLPPipeline:
    """NLP Pipeline for text processing and analysis"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        # Grammar pattern for noun phrase extraction
        self.grammar = r"""
            NP: {<DT|PP\$>?<JJ>*<NN.*>+}  # Noun phrase
            VP: {<VB.*><NP|PP|CLAUSE>+$}  # Verb phrase
        """
        self.chunker = RegexpParser(self.grammar)
    
    def clean_text(self, text: str) -> str:
        """
        Aggressively clean and normalize text.
        Removes page numbers, headings, bullet characters, and irrelevant content.
        
        Args:
            text: Raw text input
        
        Returns:
            Cleaned text
        """
        # Remove page numbers (e.g., "Page 1", "1", "Page 1 of 10")
        text = re.sub(r'\bpage\s+\d+\b', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\b\d+\s+of\s+\d+\b', '', text, flags=re.IGNORECASE)
        
        # Remove common PDF artifacts
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)  # Standalone numbers
        text = re.sub(r'^[•\-\*\+]\s*', '', text, flags=re.MULTILINE)  # Bullet points
        text = re.sub(r'^\s*[A-Z][a-z]+\s+\d+\s*$', '', text, flags=re.MULTILINE)  # Headings like "Chapter 1"
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep punctuation for sentences
        text = re.sub(r'[^\w\s\.\,\!\?\;]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove very short lines (likely headers/footers)
        lines = text.split('\n')
        meaningful_lines = []
        for line in lines:
            line = line.strip()
            # Keep lines that are substantial (more than 20 chars or contain meaningful content)
            if len(line) > 20 or (len(line) > 10 and any(c.isalpha() for c in line)):
                meaningful_lines.append(line)
        
        text = ' '.join(meaningful_lines)
        
        # Final cleanup
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def segment_sentences(self, text: str) -> List[str]:
        """
        Segment text into sentences using NLTK.
        
        Args:
            text: Input text
        
        Returns:
            List of sentences
        """
        sentences = sent_tokenize(text)
        # Filter out very short sentences
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        return sentences
    
    def score_sentence_importance(self, sentence: str) -> float:
        """
        Score sentence importance based on noun count, verb count, and length.
        Higher score = more important for MCQ generation.
        
        Args:
            sentence: Input sentence
        
        Returns:
            Importance score (higher is better)
        """
        tokens = self.tokenize(sentence)
        pos_tags = self.pos_tag_text(tokens)
        
        noun_count = sum(1 for _, pos in pos_tags if pos.startswith('NN'))
        verb_count = sum(1 for _, pos in pos_tags if pos.startswith('VB'))
        sentence_length = len(sentence)
        word_count = len(tokens)
        
        # Score formula: nouns*3 + verbs*2 + length_factor
        # Prefer sentences with good noun/verb content and reasonable length
        score = (noun_count * 3) + (verb_count * 2) + (sentence_length * 0.1)
        
        # Penalize very short or very long sentences
        if word_count < 5:
            score *= 0.5
        if word_count > 50:
            score *= 0.8
        
        # Bonus for sentences with multiple nouns (more informative)
        if noun_count >= 3:
            score *= 1.2
        
        return score
    
    def filter_meaningful_sentences(self, sentences: List[str], min_score: float = 5.0) -> List[Tuple[str, float]]:
        """
        Filter sentences by importance score and return sorted list.
        
        Args:
            sentences: List of sentences
            min_score: Minimum importance score to keep
        
        Returns:
            List of (sentence, score) tuples, sorted by score (descending)
        """
        scored_sentences = []
        for sentence in sentences:
            score = self.score_sentence_importance(sentence)
            if score >= min_score and len(sentence.strip()) > 20:
                scored_sentences.append((sentence, score))
        
        # Sort by score (highest first)
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        return scored_sentences
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words using NLTK.
        
        Args:
            text: Input text
        
        Returns:
            List of tokens
        """
        tokens = word_tokenize(text)
        return tokens
    
    def pos_tag_text(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """
        Perform POS tagging on tokens.
        
        Args:
            tokens: List of word tokens
        
        Returns:
            List of (word, POS_tag) tuples
        """
        return pos_tag(tokens)
    
    def extract_noun_phrases(self, text: str) -> List[str]:
        """
        Extract noun phrases from text using NLTK chunking.
        Enhanced to better extract meaningful noun phrases from PDF text.
        
        Args:
            text: Input text
        
        Returns:
            List of noun phrases (all from the text)
        """
        tokens = self.tokenize(text)
        pos_tags = self.pos_tag_text(tokens)
        
        # Parse with grammar
        tree = self.chunker.parse(pos_tags)
        
        noun_phrases = []
        seen_phrases = set()
        
        for subtree in tree.subtrees():
            if subtree.label() == 'NP':
                # Extract the phrase
                phrase = ' '.join([word for word, tag in subtree.leaves()])
                phrase_lower = phrase.lower().strip()
                
                # Filter very short phrases
                if len(phrase) < 3:
                    continue
                
                # Skip if already seen (avoid duplicates)
                if phrase_lower in seen_phrases:
                    continue
                
                # Skip single-letter words
                if len(phrase.strip()) == 1:
                    continue
                
                # Verify phrase appears in original text (case-insensitive)
                if phrase_lower not in text.lower():
                    continue
                
                seen_phrases.add(phrase_lower)
                noun_phrases.append(phrase)
        
        # Also extract compound nouns (NN NN patterns) that might be missed
        for i in range(len(pos_tags) - 1):
            word1, pos1 = pos_tags[i]
            word2, pos2 = pos_tags[i + 1]
            
            # Check for compound noun patterns
            if (pos1.startswith('NN') and pos2.startswith('NN')):
                compound = f"{word1} {word2}"
                compound_lower = compound.lower()
                
                # Verify it's in text and not already added
                if compound_lower in text.lower() and compound_lower not in seen_phrases:
                    seen_phrases.add(compound_lower)
                    noun_phrases.append(compound)
        
        return noun_phrases
    
    def extract_keywords(self, text: str, top_n: int = 20) -> List[str]:
        """
        Extract keywords from text using noun phrases and POS tagging.
        
        Args:
            text: Input text
            top_n: Number of top keywords to return
        
        Returns:
            List of keywords
        """
        # Get noun phrases
        noun_phrases = self.extract_noun_phrases(text)
        
        # Also extract important words (nouns, adjectives)
        tokens = self.tokenize(text)
        pos_tags = self.pos_tag_text(tokens)
        
        # Extract nouns and adjectives
        important_words = [
            word.lower() for word, pos in pos_tags 
            if pos.startswith('NN') or pos.startswith('JJ')
            and word.lower() not in self.stop_words
            and word.lower() not in string.punctuation
        ]
        
        # Combine and get unique keywords
        all_keywords = list(set(noun_phrases + important_words))
        
        # Sort by length (longer phrases are often more meaningful)
        all_keywords.sort(key=len, reverse=True)
        
        return all_keywords[:top_n]
    
    def chunk_important_sentences(self, text: str, max_chunk_size: int = 500) -> List[str]:
        """
        Chunk text into important sentences for MCQ generation.
        Uses sentence scoring to prioritize high-quality content.
        
        Args:
            text: Input text
            max_chunk_size: Maximum characters per chunk
        
        Returns:
            List of text chunks (sorted by importance)
        """
        # Clean text aggressively
        cleaned_text = self.clean_text(text)
        
        # Segment into sentences
        sentences = self.segment_sentences(cleaned_text)
        
        # Score and filter sentences
        scored_sentences = self.filter_meaningful_sentences(sentences, min_score=5.0)
        
        # Extract just the sentences (sorted by score)
        important_sentences = [sent for sent, _ in scored_sentences]
        
        # Group sentences into chunks
        chunks = []
        current_chunk = ""
        
        for sentence in important_sentences:
            if len(current_chunk) + len(sentence) < max_chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [cleaned_text]  # Fallback to full text if no chunks
    
    def get_synonyms(self, word: str, max_synonyms: int = 3) -> List[str]:
        """
        Get synonyms for a word using NLTK WordNet.
        
        Args:
            word: Input word
            max_synonyms: Maximum number of synonyms to return
        
        Returns:
            List of synonyms
        """
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym.lower() != word.lower():
                    synonyms.add(synonym)
                    if len(synonyms) >= max_synonyms:
                        return list(synonyms)
        return list(synonyms)
    
    def get_antonyms(self, word: str, max_antonyms: int = 3) -> List[str]:
        """
        Get antonyms for a word using NLTK WordNet.
        
        Args:
            word: Input word
            max_antonyms: Maximum number of antonyms to return
        
        Returns:
            List of antonyms
        """
        antonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                for antonym in lemma.antonyms():
                    antonyms.add(antonym.name().replace('_', ' '))
                    if len(antonyms) >= max_antonyms:
                        return list(antonyms)
        return list(antonyms)
    
    def get_related_nouns(self, word: str, max_related: int = 5) -> List[str]:
        """
        Get related nouns from WordNet (hypernyms, hyponyms, meronyms).
        Useful for generating realistic distractors.
        
        Args:
            word: Input word
            max_related: Maximum number of related nouns to return
        
        Returns:
            List of related nouns
        """
        related = set()
        
        for syn in wordnet.synsets(word, pos=wordnet.NOUN):
            # Get hypernyms (more general terms)
            for hypernym in syn.hypernyms()[:2]:
                for lemma in hypernym.lemmas():
                    name = lemma.name().replace('_', ' ')
                    if name.lower() != word.lower():
                        related.add(name)
            
            # Get hyponyms (more specific terms)
            for hyponym in syn.hyponyms()[:2]:
                for lemma in hyponym.lemmas():
                    name = lemma.name().replace('_', ' ')
                    if name.lower() != word.lower():
                        related.add(name)
            
            # Get meronyms (part-of relationships)
            for meronym in syn.part_meronyms()[:2]:
                for lemma in meronym.lemmas():
                    name = lemma.name().replace('_', ' ')
                    if name.lower() != word.lower():
                        related.add(name)
            
            if len(related) >= max_related:
                break
        
        return list(related)[:max_related]

