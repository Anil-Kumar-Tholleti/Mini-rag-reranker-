"""
Comprehensive evaluation script for Mini RAG + Reranker system.
Tests both baseline and reranker modes on 8 test questions.
"""

import json
import requests
import time
from typing import Dict, List, Any
import sys
import os

# Add the parent directory to the path to import search modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from search.baseline import fetch_chunks
from search.reranker import rerank


class MiniRAGEvaluator:
    def __init__(self, api_url: str = "http://127.0.0.1:8000"):
        """Initialize the evaluator."""
        self.api_url = api_url
        self.test_questions = self._load_test_questions()
        
    def _load_test_questions(self) -> Dict[str, List[Dict]]:
        """Load test questions from JSON file."""
        try:
            with open('test_questions.json', 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print("test_questions.json not found. Using default questions.")
            return self._get_default_questions()
    
    def _get_default_questions(self) -> Dict[str, List[Dict]]:
        """Default test questions if JSON file is not available."""
        return {
            "easy": [
                {
                    "question": "What are the basic safety protocols for industrial robots?",
                    "expected_keywords": ["robot", "safety", "protocol", "ISO 10218"],
                    "difficulty": "easy"
                }
            ],
            "medium": [
                {
                    "question": "What are the key differences between EN 954-1 and IEC 61508 safety standards?",
                    "expected_keywords": ["EN 954-1", "IEC 61508", "safety standard", "difference"],
                    "difficulty": "medium"
                }
            ],
            "hard": [
                {
                    "question": "Explain the relationship between SIL and PL in functional safety standards.",
                    "expected_keywords": ["SIL", "Performance Level", "PL", "functional safety"],
                    "difficulty": "hard"
                }
            ]
        }
    
    def _test_api_connection(self) -> bool:
        """Test if the API is running."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def _query_api(self, question: str, mode: str = "baseline", k: int = 5) -> Dict[str, Any]:
        """Query the API with a question."""
        try:
            payload = {
                "q": question,
                "k": k,
                "mode": mode
            }
            
            response = requests.post(
                f"{self.api_url}/ask",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "error": f"API returned status {response.status_code}",
                    "answer": None,
                    "contexts": []
                }
                
        except requests.exceptions.RequestException as e:
            return {
                "error": f"Request failed: {str(e)}",
                "answer": None,
                "contexts": []
            }
    
    def _query_direct(self, question: str, mode: str = "baseline", k: int = 5) -> Dict[str, Any]:
        """Query the search modules directly (fallback when API is not available)."""
        try:
            # Get baseline results
            candidates = fetch_chunks(question, top_k=k)
            
            reranker_used = False
            if mode == "reranker" and candidates:
                candidates = rerank(question, candidates)
                reranker_used = True
            
            # Format response similar to API
            contexts = []
            answer = None
            
            if candidates:
                best_candidate = candidates[0]
                answer = best_candidate["chunk"]
                
                contexts = [
                    {
                        "chunk": candidate["chunk"],
                        "doc_name": candidate["doc_name"],
                        "title": candidate["title"],
                        "url": candidate["url"],
                        "score": candidate["score"],
                        "chunk_id": candidate.get("chunk_id"),
                        "word_count": candidate.get("word_count"),
                        "vector_score": candidate.get("vector_score"),
                        "bm25_score": candidate.get("bm25_score")
                    }
                    for candidate in candidates
                ]
            
            return {
                "answer": answer,
                "contexts": contexts,
                "reranker_used": reranker_used,
                "reason": None if answer else "No results found"
            }
            
        except Exception as e:
            return {
                "error": f"Direct query failed: {str(e)}",
                "answer": None,
                "contexts": []
            }
    
    def _calculate_keyword_score(self, text: str, expected_keywords: List[str]) -> float:
        """Calculate how many expected keywords are found in the text."""
        if not text or not expected_keywords:
            return 0.0
        
        text_lower = text.lower()
        found_keywords = sum(1 for keyword in expected_keywords if keyword.lower() in text_lower)
        return found_keywords / len(expected_keywords)
    
    def _evaluate_response(self, response: Dict[str, Any], expected_keywords: List[str]) -> Dict[str, Any]:
        """Evaluate a single response."""
        evaluation = {
            "has_answer": response.get("answer") is not None,
            "answer_length": len(response.get("answer", "")),
            "num_contexts": len(response.get("contexts", [])),
            "keyword_score": 0.0,
            "avg_context_score": 0.0,
            "reranker_used": response.get("reranker_used", False),
            "error": response.get("error")
        }
        
        # Calculate keyword score
        if response.get("answer"):
            evaluation["keyword_score"] = self._calculate_keyword_score(
                response["answer"], expected_keywords
            )
        
        # Calculate average context score
        contexts = response.get("contexts", [])
        if contexts:
            scores = [ctx.get("score", 0) for ctx in contexts]
            evaluation["avg_context_score"] = sum(scores) / len(scores)
        
        return evaluation
    
    def run_evaluation(self, use_api: bool = True) -> Dict[str, Any]:
        """Run comprehensive evaluation."""
        print("Mini RAG + Reranker Evaluation")
        print("=" * 60)
        
        # Test API connection
        if use_api:
            if not self._test_api_connection():
                print("⚠️  API not available, using direct module access")
                use_api = False
            else:
                print("✓ API connection successful")
        
        results = {
            "baseline": {"easy": [], "medium": [], "hard": []},
            "reranker": {"easy": [], "medium": [], "hard": []},
            "summary": {}
        }
        
        # Test both modes
        for mode in ["baseline", "reranker"]:
            print(f"\n🔍 Testing {mode.upper()} mode")
            print("-" * 40)
            
            for difficulty in ["easy", "medium", "hard"]:
                questions = self.test_questions.get(difficulty, [])
                print(f"\n📝 {difficulty.upper()} questions ({len(questions)} questions)")
                
                difficulty_results = []
                
                for i, test_case in enumerate(questions, 1):
                    question = test_case["question"]
                    expected_keywords = test_case["expected_keywords"]
                    
                    print(f"  {i}. {question[:60]}...")
                    
                    # Query the system
                    if use_api:
                        response = self._query_api(question, mode)
                    else:
                        response = self._query_direct(question, mode)
                    
                    # Evaluate response
                    evaluation = self._evaluate_response(response, expected_keywords)
                    evaluation["question"] = question
                    evaluation["expected_keywords"] = expected_keywords
                    
                    difficulty_results.append(evaluation)
                    
                    # Print result
                    if evaluation["error"]:
                        print(f"    ❌ Error: {evaluation['error']}")
                    elif evaluation["has_answer"]:
                        print(f"    ✓ Answer: {evaluation['answer_length']} chars, "
                              f"Keyword score: {evaluation['keyword_score']:.2f}, "
                              f"Avg score: {evaluation['avg_context_score']:.3f}")
                    else:
                        print(f"    ⚠️  No answer returned")
                
                results[mode][difficulty] = difficulty_results
        
        # Calculate summary statistics
        self._calculate_summary(results)
        
        return results
    
    def _calculate_summary(self, results: Dict[str, Any]):
        """Calculate summary statistics."""
        summary = {}
        
        for mode in ["baseline", "reranker"]:
            mode_summary = {
                "total_questions": 0,
                "answered_questions": 0,
                "avg_keyword_score": 0.0,
                "avg_context_score": 0.0,
                "avg_answer_length": 0.0
            }
            
            all_evaluations = []
            for difficulty in ["easy", "medium", "hard"]:
                all_evaluations.extend(results[mode][difficulty])
            
            if all_evaluations:
                mode_summary["total_questions"] = len(all_evaluations)
                mode_summary["answered_questions"] = sum(1 for e in all_evaluations if e["has_answer"])
                mode_summary["avg_keyword_score"] = sum(e["keyword_score"] for e in all_evaluations) / len(all_evaluations)
                mode_summary["avg_context_score"] = sum(e["avg_context_score"] for e in all_evaluations) / len(all_evaluations)
                mode_summary["avg_answer_length"] = sum(e["answer_length"] for e in all_evaluations) / len(all_evaluations)
            
            summary[mode] = mode_summary
        
        results["summary"] = summary
    
    def print_results(self, results: Dict[str, Any]):
        """Print evaluation results in a formatted way."""
        print("\n" + "=" * 60)
        print("📊 EVALUATION RESULTS")
        print("=" * 60)
        
        # Summary comparison
        print("\n📈 SUMMARY COMPARISON")
        print("-" * 40)
        
        baseline_summary = results["summary"]["baseline"]
        reranker_summary = results["summary"]["reranker"]
        
        print(f"{'Metric':<25} {'Baseline':<12} {'Reranker':<12} {'Improvement':<12}")
        print("-" * 65)
        
        answered_baseline = baseline_summary["answered_questions"]
        answered_reranker = reranker_summary["answered_questions"]
        answered_improvement = ((answered_reranker - answered_baseline) / max(answered_baseline, 1)) * 100
        
        keyword_baseline = baseline_summary["avg_keyword_score"]
        keyword_reranker = reranker_summary["avg_keyword_score"]
        keyword_improvement = ((keyword_reranker - keyword_baseline) / max(keyword_baseline, 0.001)) * 100
        
        context_baseline = baseline_summary["avg_context_score"]
        context_reranker = reranker_summary["avg_context_score"]
        context_improvement = ((context_reranker - context_baseline) / max(context_baseline, 0.001)) * 100
        
        print(f"{'Questions Answered':<25} {answered_baseline:<12} {answered_reranker:<12} {answered_improvement:+.1f}%")
        print(f"{'Avg Keyword Score':<25} {keyword_baseline:.3f} {keyword_reranker:.3f} {keyword_improvement:+.1f}%")
        print(f"{'Avg Context Score':<25} {context_baseline:.3f} {context_reranker:.3f} {context_improvement:+.1f}%")
        
        # Detailed results by difficulty
        print(f"\n📋 DETAILED RESULTS BY DIFFICULTY")
        print("-" * 40)
        
        for difficulty in ["easy", "medium", "hard"]:
            print(f"\n🎯 {difficulty.upper()}")
            
            baseline_results = results["baseline"][difficulty]
            reranker_results = results["reranker"][difficulty]
            
            for i, (baseline, reranker) in enumerate(zip(baseline_results, reranker_results), 1):
                print(f"\n  Question {i}: {baseline['question'][:50]}...")
                
                baseline_status = "✓" if baseline["has_answer"] else "❌"
                reranker_status = "✓" if reranker["has_answer"] else "❌"
                
                print(f"    Baseline: {baseline_status} Keyword: {baseline['keyword_score']:.2f}, Score: {baseline['avg_context_score']:.3f}")
                print(f"    Reranker: {reranker_status} Keyword: {reranker['keyword_score']:.2f}, Score: {reranker['avg_context_score']:.3f}")
                
                if baseline["keyword_score"] < reranker["keyword_score"]:
                    print(f"    🎉 Reranker improved keyword matching!")
                elif baseline["keyword_score"] > reranker["keyword_score"]:
                    print(f"    📉 Reranker decreased keyword matching")
                else:
                    print(f"    ➡️  No change in keyword matching")


def main():
    """Main function to run evaluation."""
    evaluator = MiniRAGEvaluator()
    
    # Run evaluation
    results = evaluator.run_evaluation(use_api=True)
    
    # Print results
    evaluator.print_results(results)
    
    # Save results to file
    with open('evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to evaluation_results.json")
    print("\n🎯 Evaluation complete!")


if __name__ == "__main__":
    main()
