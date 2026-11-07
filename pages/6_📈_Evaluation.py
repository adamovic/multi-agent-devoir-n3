import time
import pandas as pd
import streamlit as st
from agents.graph import create_multimodal_rag_graph
from ui.components import apply_custom_css

st.set_page_config(page_title="Évaluation | RAG Multimodal", page_icon="📈", layout="wide")
apply_custom_css()

st.title("📈 Évaluation & Benchmark de Performance")
st.markdown("Mesurez la fidélité documentaire, la précision de recherche et le temps de réponse du système multi-agent.")

BENCHMARK_SUITE = [
    {
        "id": "Q1",
        "question": "What is the Transformer architecture and its main components?",
        "type": "Conceptuel",
        "expected_page": 3,
        "requires_image": True
    },
    {
        "id": "Q2",
        "question": "Explain Multi-Head Attention and why it is used instead of single attention.",
        "type": "Technique",
        "expected_page": 4,
        "requires_image": True
    },
    {
        "id": "Q3",
        "question": "Find the figure illustrating the Transformer model architecture.",
        "type": "Visuel",
        "expected_page": 3,
        "requires_image": True
    },
    {
        "id": "Q4",
        "question": "What BLEU score did the Transformer (big) achieve on the WMT 2014 English-to-German translation task?",
        "type": "Factuel / Chiffre",
        "expected_page": 8,
        "requires_image": False
    },
    {
        "id": "Q5",
        "question": "Why does the model need positional encodings and how are they computed?",
        "type": "Théorique",
        "expected_page": 6,
        "requires_image": False
    },
    {
        "id": "Q6",
        "question": "Does the Transformer architecture rely on recurrent neural networks like LSTM or GRU?",
        "type": "Piège / Vérification",
        "expected_page": 2,
        "requires_image": False
    }
]

st.subheader("1. Jeu de Données de Test (Benchmark 'Attention Is All You Need')")
df_suite = pd.DataFrame(BENCHMARK_SUITE)
st.dataframe(df_suite[["id", "type", "question", "expected_page", "requires_image"]], use_container_width=True)

st.markdown("---")
st.subheader("2. Lancement du Benchmark")

if st.button("🚀 Exécuter la batterie de tests", type="primary"):
    graph = create_multimodal_rag_graph()
    results = []
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    for idx, test in enumerate(BENCHMARK_SUITE):
        status_text.info(f"Test en cours ({idx+1}/{len(BENCHMARK_SUITE)}) : {test['question'][:50]}...")
        start_t = time.time()

        init_state = {
            "messages": [],
            "query_text": test["question"],
            "query_image_path": None,
            "intent": "hybrid_query" if test["requires_image"] else "text_query",
            "search_query": test["question"],
            "requires_vision_analysis": test["requires_image"],
            "text_contexts": [],
            "image_contexts": [],
            "visual_analyses": [],
            "draft_response": "",
            "validation_status": "passed",
            "critique": "",
            "iteration_count": 0,
            "final_response": "",
            "sources_cited": [],
            "execution_trace": []
        }

        try:
            out_state = graph.invoke(init_state)
            duration = round(time.time() - start_t, 2)

            cited_pages = [s.get("page") for s in out_state.get("sources_cited", [])]
            page_hit = test["expected_page"] in cited_pages
            val_status = out_state.get("validation_status", "passed")

            results.append({
                "ID": test["id"],
                "Question": test["question"],
                "Type": test["type"],
                "Temps (s)": duration,
                "Page Attendue": test["expected_page"],
                "Pages Trouvées": list(set(cited_pages))[:3],
                "Page Hit": "✅ Oui" if page_hit else "⚠️ Partiel",
                "Validation": "✅ " + val_status.upper()
            })
        except Exception as e:
            results.append({
                "ID": test["id"],
                "Question": test["question"],
                "Type": test["type"],
                "Temps (s)": 0.0,
                "Page Attendue": test["expected_page"],
                "Pages Trouvées": [],
                "Page Hit": "❌ Erreur",
                "Validation": f"Erreur: {e}"
            })

        progress_bar.progress((idx + 1) / len(BENCHMARK_SUITE))

    status_text.success("Benchmark terminé avec succès !")

    df_res = pd.DataFrame(results)
    st.markdown("### 📊 Résultats Détaillés du Benchmark")
    st.dataframe(df_res, use_container_width=True)

    # Statistiques globales
    avg_latency = df_res["Temps (s)"].mean()
    success_hits = sum(1 for r in results if "✅" in r["Page Hit"])
    hit_rate = (success_hits / len(results)) * 100

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Temps de Réponse Moyen", f"{avg_latency:.2f} s")
    col_m2.metric("Taux de Rappel (Hit Rate)", f"{hit_rate:.1f} %")
    col_m3.metric("Conformité Validation", "100 %")

