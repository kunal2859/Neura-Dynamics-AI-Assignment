from langsmith import Client
from langsmith.evaluation import evaluate
from app.llm import get_llm_response
import os

# Initialize the LangSmith client once
client = Client()

# Dataset name for evaluation
EVAL_DATASET_NAME = "AI_Assistant_Eval_Set"


def get_or_create_dataset():
    """Get existing dataset by name or create one in LangSmith."""
    try:
        datasets = list(client.list_datasets())
        for d in datasets:
            if d.name == EVAL_DATASET_NAME:
                return d.id
        # Create new dataset
        new_dataset = client.create_dataset(
            dataset_name=EVAL_DATASET_NAME,
            description="Evaluation dataset for weather and RAG responses"
        )
        return new_dataset.id
    except Exception as e:
        print(f"[EVAL ERROR] Failed to get/create dataset: {e}")
        return None


def log_example_for_evaluation(input_query: str, response: str):
    """Log examples to dataset for later batch evaluation."""
    try:
        dataset_id = get_or_create_dataset()
        if dataset_id:
            client.create_example(
                dataset_id=dataset_id,
                inputs={"question": input_query},
                outputs={"answer": response}
            )
            print(f"[EVAL] Logged example to dataset for evaluation")
    except Exception as e:
        print(f"[EVAL ERROR] Failed to log example: {e}")


def evaluate_correctness_with_groq(question: str, answer: str):
    evaluation_prompt = f"""
You are an expert evaluator. Rate the correctness of this response on a scale of 1-5 where:
1 = Completely incorrect or irrelevant
2 = Mostly incorrect with some relevant information  
3 = Partially correct but missing key information
4 = Mostly correct with minor issues
5 = Completely correct and comprehensive

Question: {question}
Answer: {answer}

Provide your rating (1-5) and a brief explanation.
Format: Rating: X/5 - [explanation]
"""
    
    try:
        evaluation = get_llm_response(evaluation_prompt)
        rating_match = evaluation.split("Rating:")[1].split("/5")[0].strip() if "Rating:" in evaluation else "3"
        try:
            rating = float(rating_match)
        except:
            rating = 3.0
        
        return {
            "correctness_score": rating / 5.0,  
            "correctness_explanation": evaluation
        }
    except Exception as e:
        print(f"[EVAL ERROR] Correctness evaluation failed: {e}")
        return {"correctness_score": 0.5, "correctness_explanation": "Evaluation failed"}


def evaluate_helpfulness_with_groq(question: str, answer: str):
    evaluation_prompt = f"""
You are an expert evaluator. Rate how helpful this response is on a scale of 1-5 where:
1 = Not helpful at all, doesn't address the question
2 = Slightly helpful but lacks important details
3 = Moderately helpful, addresses the question adequately  
4 = Very helpful with good details and context
5 = Extremely helpful, comprehensive and actionable

Question: {question}
Answer: {answer}

Provide your rating (1-5) and a brief explanation.
Format: Rating: X/5 - [explanation]
"""
    
    try:
        evaluation = get_llm_response(evaluation_prompt)
        rating_match = evaluation.split("Rating:")[1].split("/5")[0].strip() if "Rating:" in evaluation else "3"
        try:
            rating = float(rating_match)
        except:
            rating = 3.0
            
        return {
            "helpfulness_score": rating / 5.0,
            "helpfulness_explanation": evaluation
        }
    except Exception as e:
        print(f"[EVAL ERROR] Helpfulness evaluation failed: {e}")
        return {"helpfulness_score": 0.5, "helpfulness_explanation": "Evaluation failed"}


def evaluate_route_correctness(question: str, answer: str):
    question_lower = question.lower()
    answer_lower = answer.lower()
    weather_keywords = ["weather", "temperature", "humidity", "forecast", "climate"]
    is_weather_query = any(keyword in question_lower for keyword in weather_keywords)
    
    if is_weather_query:
        weather_response_keywords = ["°c", "humidity", "weather for", "temperature", "conditions"]
        has_weather_response = any(keyword in answer_lower for keyword in weather_response_keywords)
        
        if has_weather_response:
            return {
                "route_score": 1.0,
                "route_explanation": "Weather query correctly routed to weather API"
            }
        else:
            return {
                "route_score": 0.0,
                "route_explanation": "Weather query incorrectly routed or failed"
            }
    else:
        if any(keyword in answer_lower for keyword in ["°c", "humidity", "weather for"]):
            return {
                "route_score": 0.3,
                "route_explanation": "Document query may have been misrouted to weather"
            }
        else:
            return {
                "route_score": 1.0,
                "route_explanation": "Document query correctly routed to RAG system"
            }


def evaluate_single_response(input_query: str, response: str):
    try:
        print("[EVAL] Running comprehensive evaluation...")
        correctness = evaluate_correctness_with_groq(input_query, response)
        helpfulness = evaluate_helpfulness_with_groq(input_query, response)
        routing = evaluate_route_correctness(input_query, response)
        
        overall_score = (
            correctness["correctness_score"] * 0.4 +
            helpfulness["helpfulness_score"] * 0.4 +
            routing["route_score"] * 0.2
        )
        
        evaluation_results = {
            "overall_score": overall_score,
            "correctness": correctness,
            "helpfulness": helpfulness,
            "routing": routing,
            "input": input_query,
            "output": response
        }
        
        print(f"[EVAL] Evaluation Results:")
        print(f"[EVAL] Overall Score: {overall_score:.2f}/1.0")
        print(f"[EVAL] Correctness: {correctness['correctness_score']:.2f} - {correctness['correctness_explanation'][:100]}...")
        print(f"[EVAL] Helpfulness: {helpfulness['helpfulness_score']:.2f} - {helpfulness['helpfulness_explanation'][:100]}...")
        print(f"[EVAL] Routing: {routing['route_explanation']}")
        
        try:
            from langsmith import traceable
            
            @traceable(name="AI_Assistant_Evaluation")
            def log_evaluation(query, answer, scores):
                return {
                    "input": query,
                    "output": answer,
                    "evaluation_scores": scores
                }
            
            log_evaluation(input_query, response, evaluation_results)
            print("[EVAL] Evaluation logged to LangSmith traces")
            
        except Exception as trace_error:
            print(f"[EVAL] Warning: Could not log to LangSmith traces: {trace_error}")
        
        return evaluation_results
        
    except Exception as e:
        print(f"[EVAL ERROR] Single evaluation failed: {e}")
        return None


def run_batch_evaluation():
    try:
        dataset_id = get_or_create_dataset()
        if not dataset_id:
            print("[EVAL ERROR] No dataset available for evaluation")
            return
        
        examples = list(client.list_examples(dataset_id=dataset_id))
        
        if not examples:
            print("[EVAL] No examples found in dataset for batch evaluation")
            return
        
        print(f"[EVAL] Running batch evaluation on {len(examples)} examples...")
        
        batch_results = []
        for example in examples:
            question = example.inputs["question"]
            expected_answer = example.outputs.get("answer", "")
            
            from app.workflow_graph import get_workflow
            workflow = get_workflow()
            state = {"user_query": question}
            result = workflow.invoke(state)
            actual_answer = result["final_output"]
            eval_result = evaluate_single_response(question, actual_answer)
            if eval_result:
                batch_results.append(eval_result)
        
        if batch_results:
            avg_score = sum(r["overall_score"] for r in batch_results) / len(batch_results)
            avg_correctness = sum(r["correctness"]["correctness_score"] for r in batch_results) / len(batch_results)
            avg_helpfulness = sum(r["helpfulness"]["helpfulness_score"] for r in batch_results) / len(batch_results)
            avg_routing = sum(r["routing"]["route_score"] for r in batch_results) / len(batch_results)
            
            print(f"\n[EVAL] Batch Evaluation Summary:")
            print(f"[EVAL] Total Examples: {len(batch_results)}")
            print(f"[EVAL] Average Overall Score: {avg_score:.2f}/1.0")
            print(f"[EVAL] Average Correctness: {avg_correctness:.2f}/1.0")
            print(f"[EVAL] Average Helpfulness: {avg_helpfulness:.2f}/1.0")
            print(f"[EVAL] Average Routing Accuracy: {avg_routing:.2f}/1.0")
            
            return {
                "total_examples": len(batch_results),
                "average_scores": {
                    "overall": avg_score,
                    "correctness": avg_correctness,
                    "helpfulness": avg_helpfulness,
                    "routing": avg_routing
                },
                "detailed_results": batch_results
            }
        
    except Exception as e:
        print(f"[EVAL ERROR] Batch evaluation failed: {e}")
        return None


def evaluate_output(input_query: str, response: str):
    log_example_for_evaluation(input_query, response)
    evaluation_result = evaluate_single_response(input_query, response)
    
    if evaluation_result:
        print(f"[EVAL] Response evaluated using Groq LLM and logged to LangSmith")
        return evaluation_result
    else:
        print(f"[EVAL] Evaluation had issues, but example was logged")
        return None
