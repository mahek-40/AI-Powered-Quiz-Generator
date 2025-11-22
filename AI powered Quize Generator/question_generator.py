"""
Question Generator Module
Generates MCQs using HuggingFace Transformers models
"""

from typing import List, Dict, Optional
import random
import re
from nlp_pipeline import NLPPipeline

# Lazy import of transformers to avoid startup errors
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    TRANSFORMERS_AVAILABLE = True
except Exception as e:
    print(f"Warning: Transformers not available: {e}")
    TRANSFORMERS_AVAILABLE = False
    pipeline = None
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None


class QuestionGenerator:
    """Generate MCQs from text using HuggingFace models"""
    
    def __init__(self):
        """Initialize question generation models"""
        self.nlp_pipeline = NLPPipeline()
        self.summarizer = None
        self.qg_tokenizer = None
        self.qg_model = None
        self.qg_pipeline = None
        
        # Skip model initialization to allow server to start immediately
        # Models are optional - MCQ generation works without them using NLTK
        # Uncomment below if you want to preload transformers models
        # if TRANSFORMERS_AVAILABLE:
        #     self._initialize_models()
    
    def _initialize_models(self):
        """Initialize models (called lazily) - models are optional"""
        # Skip model initialization to allow server to start immediately
        # Models will be loaded on-demand if needed
        self.summarizer = None
        self.qg_tokenizer = None
        self.qg_model = None
        self.qg_pipeline = None
        
        # Optional: Initialize models in background (commented out for faster startup)
        # Uncomment below if you want to preload models (will take time on first run)
        """
        # Initialize summarization model
        try:
            self.summarizer = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                tokenizer="facebook/bart-large-cnn"
            )
        except Exception as e:
            print(f"Warning: Could not load BART model, using smaller model: {e}")
            try:
                self.summarizer = pipeline(
                    "summarization",
                    model="sshleifer/distilbart-cnn-12-6"
                )
            except Exception as e2:
                print(f"Warning: Could not load distilbart model: {e2}")
                self.summarizer = None
        
        # Initialize question generation model
        try:
            self.qg_tokenizer = AutoTokenizer.from_pretrained("iarfmoose/t5-base-question-generator")
            self.qg_model = AutoModelForSeq2SeqLM.from_pretrained("iarfmoose/t5-base-question-generator")
            self.qg_pipeline = pipeline(
                "text2text-generation",
                model=self.qg_model,
                tokenizer=self.qg_tokenizer
            )
        except Exception as e:
            print(f"Warning: Could not load T5 question generator: {e}")
            self.qg_tokenizer = None
            self.qg_model = None
            self.qg_pipeline = None
        """
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 50) -> str:
        """
        Summarize text using HuggingFace summarization model.
        
        Args:
            text: Input text
            max_length: Maximum summary length
            min_length: Minimum summary length
        
        Returns:
            Summarized text
        """
        if not self.summarizer:
            # Fallback: return first few sentences
            sentences = self.nlp_pipeline.segment_sentences(text)
            return " ".join(sentences[:3])
        
        # Truncate text if too long (models have token limits)
        max_input_length = 1024
        if len(text) > max_input_length:
            text = text[:max_input_length]
        
        try:
            summary = self.summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            return summary[0]['summary_text']
        except Exception as e:
            print(f"Summarization error: {e}")
            # Fallback
            sentences = self.nlp_pipeline.segment_sentences(text)
            return " ".join(sentences[:3])
    
    def generate_question_from_text(self, context: str, answer: str) -> Optional[str]:
        """
        Generate a meaningful question from context and answer.
        Avoids questions that just repeat the answer.
        REJECTS generic questions like "What is X?"
        
        Args:
            context: Context text
            answer: Answer text
        
        Returns:
            Generated question or None
        """
        # Clean answer - remove common words that shouldn't be in questions
        answer_clean = answer.strip()
        answer_lower = answer_clean.lower()
        
        # Find sentences containing the answer
        sentences = self.nlp_pipeline.segment_sentences(context)
        relevant_sentences = [s for s in sentences if answer_lower in s.lower() and len(s.strip()) > 25]
        
        if not relevant_sentences:
            return None
        
        # Try to create contextual questions from sentences
        for sent in relevant_sentences:
            # Create question by replacing answer with question word
            # Try different question patterns
            question_patterns = [
                f"According to the text, {sent.replace(answer_clean, 'what').replace(answer_lower, 'what')}?",
                f"Based on the text, {sent.replace(answer_clean, 'what').replace(answer_lower, 'what')}?",
                f"The text states that {sent.replace(answer_clean, 'what').replace(answer_lower, 'what')}?",
            ]
            
            for question in question_patterns:
                # Clean up question
                question = question.strip()
                if not question.endswith("?"):
                    question += "?"
                
                # Capitalize first letter
                if question:
                    question = question[0].upper() + question[1:]
                
                # Validate question
                if (question and len(question) > 30 and 
                    len(question.split()) > 7 and 
                    not self.is_generic_question(question)):
                    return question
        
        # If transformers model is available, use it
        if not self.qg_pipeline:
            return None
        
        # Format input for T5 question generator
        input_text = f"answer: {answer} context: {context}"
        
        # Truncate if too long
        max_length = 512
        if len(input_text) > max_length:
            # Keep answer and truncate context
            answer_part = f"answer: {answer} context: "
            context_part = context[:max_length - len(answer_part)]
            input_text = answer_part + context_part
        
        try:
            result = self.qg_pipeline(
                input_text,
                max_length=80,
                num_beams=4,
                early_stopping=True,
                do_sample=True,
                temperature=0.7
            )
            question = result[0]['generated_text'].strip()
            # Clean up question
            question = question.replace("question:", "").strip()
            question = question.replace("answer:", "").strip()
            
            # Validate question doesn't just repeat answer
            question_words = question.lower().split()
            answer_words = answer_lower.split()
            
            # Check if question is too similar to answer
            if answer_lower in question.lower():
                # Count how many answer words appear in question
                matching_words = sum(1 for word in answer_words if word in question_words)
                # If more than half the answer words are in the question, it's too similar
                if matching_words >= len(answer_words) * 0.5 and len(question.split()) < 8:
                    # Question is too simple, create better one
                    sentences = self.nlp_pipeline.segment_sentences(context)
                    for sent in sentences:
                        if answer_lower in sent.lower() and len(sent) > 30:
                            # Create a better question by asking about the concept differently
                            # Remove the answer and create a question
                            sent_modified = sent
                            for word in answer_words:
                                sent_modified = sent_modified.replace(word, "what", 1)
                                sent_modified = sent_modified.replace(word.capitalize(), "What", 1)
                            
                            question = f"According to the text, {sent_modified}?"
                            if not question.endswith("?"):
                                question += "?"
                            if len(question) > 20:
                                break
            
            if not question.endswith("?"):
                question += "?"
            
            # Ensure question is meaningful (not too short)
            if len(question) < 10:
                return None
            
            # REJECT generic questions
            if self.is_generic_question(question):
                # Try to create better question from context
                sentences = self.nlp_pipeline.segment_sentences(context)
                for sent in sentences:
                    if answer_lower in sent.lower() and len(sent) > 30:
                        question = f"According to the text, {sent.replace(answer_clean, 'what').replace(answer_lower, 'what')}?"
                        if not self.is_generic_question(question) and len(question.split()) > 7:
                            return question
                return None  # Reject generic question
                
            return question
        except Exception as e:
            print(f"Question generation error: {e}")
            # Better fallback
            sentences = self.nlp_pipeline.segment_sentences(context)
            for sent in sentences:
                if answer_lower in sent.lower():
                    question = f"According to the text, {sent.replace(answer_clean, 'what')}?"
                    if not question.endswith("?"):
                        question += "?"
                    if len(question) > 15:
                        return question
            # Don't create generic question - return None instead
            return None
    
    def extract_answer_from_sentence(self, sentence: str, context: str = "") -> Optional[str]:
        """
        Extract a meaningful answer from a sentence.
        Answer MUST be directly found in the sentence (not generated).
        Answer must be a noun phrase, not a full sentence.
        
        CRITICAL: Answer must exist verbatim in the sentence.
        
        Args:
            sentence: Input sentence
            context: Additional context (not used for extraction, only for validation)
        
        Returns:
            Extracted answer or None
        """
        # Extract noun phrases from the ACTUAL sentence ONLY
        noun_phrases = self.nlp_pipeline.extract_noun_phrases(sentence)
        
        if not noun_phrases:
            return None
        
        sentence_lower = sentence.lower()
        filtered_phrases = []
        stop_words = {'the', 'a', 'an', 'this', 'that', 'these', 'those', 'it', 'they', 'we', 'you', 'i', 'he', 'she'}
        generic_words = {'introduction', 'chapter', 'section', 'page', 'analysis', 'summary', 'conclusion', 'example'}
        
        for phrase in noun_phrases:
            phrase_lower = phrase.lower().strip()
            words = phrase_lower.split()
            
            # CRITICAL: Verify phrase exists in sentence (case-insensitive)
            if phrase_lower not in sentence_lower:
                # Try without leading articles
                phrase_no_article = phrase_lower
                for article in ['the ', 'a ', 'an ']:
                    if phrase_no_article.startswith(article):
                        phrase_no_article = phrase_no_article[len(article):].strip()
                        if phrase_no_article in sentence_lower:
                            phrase_lower = phrase_no_article
                            break
                else:
                    continue  # Phrase not found in sentence, skip
            
            # Skip if it's just common words
            if all(word in stop_words for word in words):
                continue
            
            # Skip single common words
            if len(words) == 1:
                if words[0] in stop_words:
                    continue
                if words[0] in generic_words:
                    continue
                if len(words[0]) < 4:  # Too short
                    continue
            
            # Skip question words
            if any(word in ['what', 'which', 'who', 'where', 'when', 'why', 'how'] for word in words):
                continue
            
            # Skip generic terms
            if any(word in generic_words for word in words):
                continue
            
            # Prefer phrases with 2-4 words (best for MCQs)
            if 2 <= len(words) <= 4:
                filtered_phrases.append(phrase)
            elif len(words) == 1 and len(words[0]) > 5:  # Single important word (longer than 5 chars)
                filtered_phrases.append(phrase)
        
        if not filtered_phrases:
            return None
        
        # Score phrases: prefer 2-3 word phrases (best for MCQs)
        best_phrase = None
        best_score = 0
        
        for phrase in filtered_phrases:
            words = phrase.split()
            word_count = len(words)
            
            # Score: prefer 2-3 word phrases
            if word_count == 2 or word_count == 3:
                score = 15 + len(phrase)
            elif word_count == 4:
                score = 10 + len(phrase)
            elif word_count == 1:
                score = 5 + len(phrase)
            else:  # 5+ words
                score = 3 + len(phrase)
            
            # Penalize if too long
            if len(phrase) > 35:
                score -= 20
            
            # Bonus for phrases that appear multiple times in sentence (more important)
            phrase_lower = phrase.lower()
            occurrences = sentence_lower.count(phrase_lower)
            if occurrences > 1:
                score += 5
            
            if score > best_score:
                best_score = score
                best_phrase = phrase
        
        # Final verification: answer MUST be in sentence
        if best_phrase:
            best_phrase_lower = best_phrase.lower()
            if best_phrase_lower not in sentence_lower:
                # Try without leading article
                for article in ['the ', 'a ', 'an ']:
                    if best_phrase_lower.startswith(article):
                        test_phrase = best_phrase_lower[len(article):].strip()
                        if test_phrase in sentence_lower:
                            return test_phrase.title() if best_phrase[0].isupper() else test_phrase
                return None
        
        return best_phrase if best_phrase else None
    
    def is_generic_question(self, question: str) -> bool:
        """
        Check if question is generic and should be rejected.
        
        Args:
            question: Question text
        
        Returns:
            True if question is generic and should be rejected
        """
        question_lower = question.lower().strip()
        words = question_lower.split()
        
        # Reject generic definition questions
        generic_patterns = [
            r'^what is (an?|the) \w+\??$',
            r'^what is an? \w+\??$',
            r'^what is the \w+\??$',
            r'^what are \w+\??$',
            r'^define \w+\.?\??$',
            r'^what does \w+ mean\??$',
            r'^what is \w+ called\??$',
        ]
        
        for pattern in generic_patterns:
            if re.match(pattern, question_lower):
                return True
        
        # Reject if question is too short or too simple
        if len(words) <= 6:
            return True
        
        # Reject if question just asks "what is X" where X is a single word
        if question_lower.startswith('what is ') and len(words) <= 4:
            return True
        
        # Reject questions that are too generic (e.g., "What is an introduction?")
        generic_starts = [
            'what is an ', 'what is a ', 'what is the ',
            'what are ', 'define ', 'what does '
        ]
        for start in generic_starts:
            if question_lower.startswith(start):
                # Check if it's just a simple definition question
                remaining = question_lower[len(start):].strip()
                remaining = remaining.rstrip('?').strip()
                if len(remaining.split()) <= 2:  # Too simple
                    return True
        
        return False
    
    def score_semantic_similarity(self, term1: str, term2: str) -> float:
        """
        Score semantic similarity between two terms using WordNet.
        Higher score = more similar.
        
        Args:
            term1: First term
            term2: Second term
        
        Returns:
            Similarity score (0.0 to 1.0)
        """
        try:
            from nltk.corpus import wordnet as wn
            
            # Get synsets for both terms
            synsets1 = wn.synsets(term1.split()[0] if term1.split() else term1, pos=wn.NOUN)
            synsets2 = wn.synsets(term2.split()[0] if term2.split() else term2, pos=wn.NOUN)
            
            if not synsets1 or not synsets2:
                return 0.0
            
            # Get maximum path similarity
            max_sim = 0.0
            for syn1 in synsets1[:3]:  # Limit to first 3 synsets
                for syn2 in synsets2[:3]:
                    try:
                        sim = syn1.path_similarity(syn2)
                        if sim and sim > max_sim:
                            max_sim = sim
                    except:
                        continue
            
            return max_sim
        except:
            return 0.0
    
    def generate_distractors(self, correct_answer: str, context: str, num_distractors: int = 3) -> List[str]:
        """
        Generate appropriate distractors ONLY from the PDF text.
        NO random words, NO WordNet terms that aren't in the text.
        
        CRITICAL: Every distractor MUST appear in the context text.
        
        Args:
            correct_answer: The correct answer
            context: Context text to extract distractors from (PDF text)
            num_distractors: Number of distractors needed
        
        Returns:
            List of distractor options (ALL from context text)
        """
        distractors = []
        correct_lower = correct_answer.lower().strip()
        context_lower = context.lower()
        
        # FORBIDDEN generic terms that should never be distractors
        forbidden_terms = {
            'introduction', 'chapter', 'section', 'page', 'analysis', 'summary', 
            'conclusion', 'example', 'the', 'a', 'an', 'this', 'that', 'it', 
            'they', 'we', 'you', 'i', 'he', 'she', 'what', 'which', 'who',
            'associate in nursing', 'associate', 'nursing'
        }
        
        # Strategy 1: Extract ALL noun phrases from context (PRIMARY source)
        context_noun_phrases = self.nlp_pipeline.extract_noun_phrases(context)
        
        # Filter and score noun phrases
        candidate_distractors = []
        for phrase in context_noun_phrases:
            phrase_lower = phrase.lower().strip()
            phrase_words = phrase_lower.split()
            
            # CRITICAL: Must appear in context (case-insensitive)
            if phrase_lower not in context_lower:
                continue
            
            # Skip if identical to correct answer
            if phrase_lower == correct_lower:
                continue
            
            # Skip if it contains or is contained in correct answer
            if correct_lower in phrase_lower or phrase_lower in correct_lower:
                continue
            
            # Skip forbidden generic terms
            if any(word in forbidden_terms for word in phrase_words):
                continue
            
            # Skip very short phrases
            if len(phrase_words) == 1 and len(phrase) < 5:
                continue
            
            # Skip single common words
            if len(phrase_words) == 1 and phrase_lower in ['the', 'a', 'an', 'this', 'that']:
                continue
            
            # Prefer 2-4 word phrases (best for MCQs)
            if len(phrase_words) > 5:
                continue  # Too long
            
            # Score by semantic similarity (we want similar but not identical)
            similarity = self.score_semantic_similarity(correct_answer, phrase)
            
            # Prefer terms with moderate similarity (0.2-0.7) - similar enough to be plausible
            # but different enough to be wrong
            if 0.15 <= similarity <= 0.75:
                score = 10 + similarity * 10  # Higher score for moderate similarity
            elif 0.05 <= similarity < 0.15:
                score = 5 + similarity * 5  # Lower score but acceptable
            else:
                score = similarity * 2  # Very low score
            
            # Bonus for 2-3 word phrases
            if 2 <= len(phrase_words) <= 3:
                score += 3
            
            candidate_distractors.append((phrase, score, similarity))
        
        # Sort by score (highest first)
        candidate_distractors.sort(key=lambda x: x[1], reverse=True)
        
        # Take top candidates
        for phrase, _, _ in candidate_distractors:
            phrase_lower = phrase.lower().strip()
            
            # Final check: must be in context
            if phrase_lower not in context_lower:
                continue
            
            # Avoid duplicates
            if phrase_lower not in [d.lower() for d in distractors]:
                distractors.append(phrase)
                if len(distractors) >= num_distractors:
                    break
        
        # Strategy 2: If still need more, extract individual nouns from context
        if len(distractors) < num_distractors:
            sentences = self.nlp_pipeline.segment_sentences(context)
            all_nouns = []
            
            for sent in sentences:
                tokens = self.nlp_pipeline.tokenize(sent)
                pos_tags = self.nlp_pipeline.pos_tag_text(tokens)
                
                for word, pos in pos_tags:
                    if pos.startswith('NN') and len(word) > 4:  # Nouns longer than 4 chars
                        word_lower = word.lower()
                        
                        # CRITICAL: Must appear in context
                        if word_lower not in context_lower:
                            continue
                        
                        # Skip if same as correct answer
                        if word_lower == correct_lower:
                            continue
                        
                        # Skip forbidden terms
                        if word_lower in forbidden_terms:
                            continue
                        
                        # Skip if already in distractors
                        if word_lower in [d.lower() for d in distractors]:
                            continue
                        
                        # Check semantic similarity
                        similarity = self.score_semantic_similarity(correct_answer, word)
                        if similarity >= 0.1:  # Must have some similarity
                            all_nouns.append((word, similarity))
            
            # Sort by similarity
            all_nouns.sort(key=lambda x: x[1], reverse=True)
            
            for noun, _ in all_nouns:
                if noun.lower() not in [d.lower() for d in distractors]:
                    distractors.append(noun)
                    if len(distractors) >= num_distractors:
                        break
        
        # Strategy 3: Extract keywords from text (as last resort)
        if len(distractors) < num_distractors:
            keywords = self.nlp_pipeline.extract_keywords(context, top_n=100)
            
            for keyword in keywords:
                keyword_lower = keyword.lower().strip()
                
                # CRITICAL: Must be in context
                if keyword_lower not in context_lower:
                    continue
                
                if keyword_lower == correct_lower:
                    continue
                
                if correct_lower in keyword_lower or keyword_lower in correct_lower:
                    continue
                
                if keyword_lower in forbidden_terms:
                    continue
                
                if keyword_lower in [d.lower() for d in distractors]:
                    continue
                
                # Check semantic similarity
                similarity = self.score_semantic_similarity(correct_answer, keyword)
                if similarity >= 0.1:
                    distractors.append(keyword)
                    if len(distractors) >= num_distractors:
                        break
        
        # NEVER use WordNet or random words - return only what's in the PDF
        # If we don't have enough, return what we have (better than random)
        return distractors[:num_distractors]
    
    def validate_mcq(self, mcq: Dict, context: str, seen_questions: set) -> bool:
        """
        STRICT validation of MCQ before accepting it.
        Rejects generic questions and ensures ALL options are from PDF text.
        
        CRITICAL: Every option MUST appear in the context text.
        
        Args:
            mcq: MCQ dictionary to validate
            context: Original context text (PDF text)
            seen_questions: Set of already-seen question keys
        
        Returns:
            True if MCQ is valid, False otherwise
        """
        question = mcq.get('question', '').strip()
        correct_answer_letter = mcq.get('correct_answer', '')
        options = mcq.get('options', {})
        context_lower = context.lower()
        
        # Validation 1: Question must be > 7 words
        question_words = question.split()
        if len(question_words) <= 7:
            return False
        
        # Validation 2: Question must be meaningful (not too short)
        if len(question) < 30:
            return False
        
        # Validation 3: REJECT generic questions
        if self.is_generic_question(question):
            return False
        
        # Validation 4: Correct answer must exist
        correct_option = options.get(correct_answer_letter, '').strip()
        if not correct_option:
            return False
        
        correct_lower = correct_option.lower().strip()
        
        # Validation 5: Correct answer MUST appear in context (case-insensitive)
        if correct_lower not in context_lower:
            return False
        
        # Validation 6: Correct answer must be a noun phrase (not a full sentence)
        if len(correct_option.split()) > 5:
            return False
        
        # Validation 7: Correct answer must not be a forbidden generic term
        forbidden_terms = {
            'introduction', 'chapter', 'section', 'page', 'analysis', 'summary',
            'conclusion', 'example', 'associate in nursing', 'associate', 'nursing'
        }
        if any(term in correct_lower for term in forbidden_terms):
            return False
        
        # Validation 8: All options must be unique
        option_values = [opt.strip() for opt in options.values()]
        option_lowers = [opt.lower() for opt in option_values]
        if len(option_lowers) != len(set(option_lowers)):
            return False
        
        # Validation 9: Options must be plausible (not empty, reasonable length)
        for opt in option_values:
            if not opt or len(opt.strip()) < 2:
                return False
            if len(opt.strip()) > 45:  # Too long
                return False
        
        # Validation 10: ALL distractors MUST appear in context (MANDATORY)
        for letter, opt in options.items():
            if letter == correct_answer_letter:
                continue  # Skip correct answer (already validated)
            
            opt_lower = opt.lower().strip()
            
            # CRITICAL: Distractor MUST appear in context
            if opt_lower not in context_lower:
                return False  # REJECT if not in PDF
            
            # Reject forbidden generic terms
            if any(term in opt_lower for term in forbidden_terms):
                return False
        
        # Validation 11: Distractors must be semantically related to correct answer
        # (at least one should have moderate similarity)
        correct_similarities = []
        for letter, opt in options.items():
            if letter == correct_answer_letter:
                continue
            similarity = self.score_semantic_similarity(correct_option, opt)
            correct_similarities.append(similarity)
        
        # At least one distractor should have some similarity (0.1+)
        if correct_similarities and max(correct_similarities) < 0.1:
            # All distractors are completely unrelated - likely wrong
            return False
        
        # Validation 12: Question must not repeat previous questions
        question_key = question[:60].lower()
        if question_key in seen_questions:
            return False
        
        # Validation 13: Question shouldn't just repeat the answer
        question_lower = question.lower()
        answer_words = correct_lower.split()
        question_words_lower = [w.lower() for w in question_words]
        
        # Count how many answer words appear in question
        matching_words = sum(1 for word in answer_words if word in question_words_lower)
        if matching_words >= len(answer_words) * 0.7 and len(question_words) < 10:
            # Question repeats too much of the answer
            return False
        
        # Validation 14: All options should be noun phrases (not sentences)
        for opt in option_values:
            if len(opt.split()) > 5:
                return False
        
        return True
    
    def generate_mcqs(self, text: str, num_questions: int = 5) -> List[Dict]:
        """
        Generate multiple choice questions from text with retry logic and validation.
        Ensures exact number of questions with up to 7 retries per question.
        
        CRITICAL: All answers and distractors MUST come from the PDF text.
        
        Args:
            text: Input text (PDF content)
            num_questions: Number of MCQs to generate (must generate exactly this many)
        
        Returns:
            List of MCQ dictionaries (exactly num_questions, or as many as possible)
        """
        # Step 1: Validate input
        if not text or len(text.strip()) < 100:
            return []  # Not enough content
        
        # Clean the text but preserve ALL content
        cleaned_text = self.nlp_pipeline.clean_text(text)
        
        # Use the FULL cleaned text - we need ALL of it
        working_text = cleaned_text
        
        # Validate we have actual content
        if len(working_text.strip()) < 100:
            return []  # Not enough content after cleaning
        
        # Step 2: Split into chunks for processing
        chunks = self.nlp_pipeline.chunk_important_sentences(working_text, max_chunk_size=800)
        
        if not chunks or len(chunks) == 0:
            chunks = [working_text]
        
        # Step 3: Collect ALL sentences from the text
        all_sentence_data = []
        for chunk in chunks:
            sentences = self.nlp_pipeline.segment_sentences(chunk)
            if not sentences:
                continue
            
            # Score and filter sentences
            scored = self.nlp_pipeline.filter_meaningful_sentences(sentences, min_score=3.0)
            for sentence, score in scored:
                if sentence and len(sentence.strip()) > 20:
                    all_sentence_data.append((sentence, chunk, score))
        
        # If no sentences found, try with lower threshold
        if not all_sentence_data:
            for chunk in chunks:
                sentences = self.nlp_pipeline.segment_sentences(chunk)
                for sentence in sentences:
                    if sentence and len(sentence.strip()) > 20:
                        all_sentence_data.append((sentence, chunk, 5.0))
        
        # Sort by score (highest first)
        all_sentence_data.sort(key=lambda x: x[2], reverse=True)
        
        if not all_sentence_data:
            return []  # No valid sentences found
        
        # Step 4: Generate MCQs with RETRY SYSTEM (7 attempts per question)
        mcqs = []
        seen_questions = set()
        sentence_index = 0
        max_total_attempts = num_questions * 20  # Allow many retries
        attempts = 0
        
        while len(mcqs) < num_questions and attempts < max_total_attempts:
            attempts += 1
            
            # Cycle through sentences
            if sentence_index >= len(all_sentence_data):
                sentence_index = 0
                random.shuffle(all_sentence_data)
            
            if not all_sentence_data:
                break
            
            sentence, chunk, score = all_sentence_data[sentence_index]
            sentence_index += 1
            
            # Skip very short sentences
            if len(sentence.strip()) < 25:
                continue
            
            # RETRY LOGIC: Try up to 7 times to generate a valid MCQ from this sentence
            mcq_generated = False
            for retry_attempt in range(7):  # 7 attempts as specified
                # Extract answer from sentence
                answer = self.extract_answer_from_sentence(sentence, chunk)
                if not answer or len(answer) < 3:
                    break  # Can't extract answer, move to next sentence
                
                # Verify answer is in sentence
                if answer.lower() not in sentence.lower():
                    break  # Answer not in sentence, skip
                
                # Skip generic/forbidden answers
                answer_lower = answer.lower().strip()
                forbidden = {'the', 'a', 'an', 'this', 'that', 'it', 'they', 'we', 'you', 
                            'what', 'which', 'introduction', 'chapter', 'section', 'analysis'}
                if answer_lower in forbidden or any(word in answer_lower for word in forbidden):
                    break
                
                # Answer must be reasonable length
                if len(answer.split()) > 5:
                    break
                
                # Generate question
                question = self.generate_question_from_text(chunk, answer)
                if not question or len(question) < 30:
                    continue  # Try again
                
                # REJECT generic questions immediately
                if self.is_generic_question(question):
                    continue  # Try again
                
                # Question must be > 7 words
                if len(question.split()) <= 7:
                    continue
                
                # Generate distractors (ONLY from PDF text)
                distractors = self.generate_distractors(answer, working_text, num_distractors=3)
                
                # Must have exactly 3 distractors
                if len(distractors) < 3:
                    continue  # Not enough distractors, try again
                
                # Verify all distractors are in PDF
                all_distractors_valid = True
                for distractor in distractors:
                    if distractor.lower() not in working_text.lower():
                        all_distractors_valid = False
                        break  # Invalid distractor found, retry
                
                if not all_distractors_valid:
                    continue  # Retry with different distractors
                
                # Create options
                options_list = [answer] + distractors[:3]
                random.shuffle(options_list)
                
                correct_index = options_list.index(answer)
                correct_letter = chr(65 + correct_index)
                
                # Create MCQ
                mcq = {
                    "question": question,
                    "options": {
                        "A": options_list[0],
                        "B": options_list[1],
                        "C": options_list[2],
                        "D": options_list[3]
                    },
                    "correct_answer": correct_letter
                }
                
                # STRICT validation before accepting
                if self.validate_mcq(mcq, working_text, seen_questions):
                    question_key = question[:60].lower()
                    seen_questions.add(question_key)
                    mcqs.append(mcq)
                    mcq_generated = True
                    break  # Success! Move to next question
            
            # If we generated a valid MCQ, continue to next iteration
            if mcq_generated:
                continue
        
        # Return exactly the requested number (or as many as possible)
        return mcqs[:num_questions]

