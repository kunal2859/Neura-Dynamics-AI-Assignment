import streamlit as st
from app.workflow_graph import get_workflow
from app.pdf_ingest import ingest_pdf_to_qdrant
from app.evaluation import evaluate_output, run_batch_evaluation

st.set_page_config(page_title="AI Weather/RAG App", layout="wide")
st.title("LangGraph AI Assistant (Weather & RAG)")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

pdf_uploaded = st.file_uploader("Upload Reference PDF (only needs to be done once)", type="pdf")
if pdf_uploaded and not st.session_state.get("pdf_loaded"):
    with open("uploaded.pdf", "wb") as f:
        f.write(pdf_uploaded.read())
    ingest_pdf_to_qdrant("uploaded.pdf")
    st.session_state["pdf_loaded"] = True
    st.success("PDF loaded into Vector DB.")

user_query = st.text_input("Ask a question about weather or the PDF:")

if st.button("Send", type="primary") and user_query:
    workflow = get_workflow()
    state = {"user_query": user_query}
    final_state = workflow.invoke(state)
    answer = final_state["final_output"]
    eval_result = evaluate_output(user_query, answer)
    st.write("**Answer:**")
    st.write(answer)
    
    if eval_result:
        st.write("**Evaluation Scores:**")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Correctness", f"{eval_result['correctness']['correctness_score']:.2f}")
        with col2:
            st.metric("Helpfulness", f"{eval_result['helpfulness']['helpfulness_score']:.2f}")
        with col3:
            st.metric("Routing", f"{eval_result['routing']['route_score']:.2f}")
    
    st.session_state.chat_history.append((user_query, answer))

for query, answer in st.session_state.chat_history:
    st.markdown(f"**Q:** {query}")
    st.markdown(f"**A:** {answer}\n---")

st.sidebar.header("Evaluation Tools")
if st.sidebar.button("Run Batch Evaluation"):
    with st.spinner("Running comprehensive evaluation with Groq..."):
        results = run_batch_evaluation()
        if results and isinstance(results, dict):
            st.sidebar.success("Batch evaluation complete!")
            st.sidebar.write("**Average Scores:**")
            
            if "average_scores" in results:
                scores = results["average_scores"]
                st.sidebar.write(f"Overall: {scores.get('overall', 0):.2f}")
                st.sidebar.write(f"Correctness: {scores.get('correctness', 0):.2f}")
                st.sidebar.write(f"Helpfulness: {scores.get('helpfulness', 0):.2f}")
                st.sidebar.write(f"Routing: {scores.get('routing', 0):.2f}")
                
            st.sidebar.write(f"**Total Examples Evaluated:** {results.get('total_examples', 0)}")
            st.sidebar.write("Check detailed results in your LangSmith dashboard")
            st.sidebar.write("[Open LangSmith](https://smith.langchain.com)")
            
        elif results is None:
            st.sidebar.error("Batch evaluation failed. Check console for errors.")
        else:
            st.sidebar.warning("No examples found for batch evaluation.")
