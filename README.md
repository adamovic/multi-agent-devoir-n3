# 🤖 Plateforme RAG Multimodal & Système Multi-Agent avec LangGraph

[Télécharger le rapport d’exécution avec captures réelles (PDF)](./Compte-rendu-execution-devoir-3.pdf)

[Télécharger le compte rendu du devoir n° 3 (PDF)](./Compte-rendu-devoir-3.pdf)

Le rapport présente l’architecture, le test d’extraction relancé et les résultats du notebook pour l’indexation, la recherche multimodale et les appels d’agent.

> **Projet Universitaire / Master IA & Big Data**  
> **Module :** Systèmes Multi-Agents & RAG Avancé  
> **Document de référence :** *Attention Is All You Need* (Vaswani et al., 2017)

---

## 🌟 Présentation du Projet

Cette plateforme implémente un système complet de **RAG Multimodal (Retrieval-Augmented Generation)** orchestré par un réseau coopératif d'agents intelligents via **LangGraph**.

Contrairement aux approches RAG traditionnelles limitées au texte, cette application :
1. **Extrait et analyse simultanément** le texte intégral et les figures scientifiques d'un document PDF complexe.
2. **Projette textes et images dans un même espace latent (512 dimensions)** grâce au modèle multimodal **OpenCLIP ViT-B-32**.
3. **Indexe et recherche par similarité cosinus** dans une base vectorielle persistante **ChromaDB**.
4. **Déploie une architecture multi-agent LangGraph** avec boucle de rétroaction et contrôle qualité anti-hallucination.
5. **Intègre un modèle Vision-Language (VLM)** pour interpréter les diagrammes techniques (Figure 1 de l'architecture Transformer, Figure 2 du Multi-Head Attention).
6. **Offre une interface moderne multipage avec Streamlit** incluant un monitoring dynamique des décisions d'agents.

---

## 🏛️ Architecture Multi-Agent (LangGraph)

Le graphe d'orchestration repose sur un état partagé et typé (`AgentState`) reliant 5 agents spécialisés :

```mermaid
graph TD
    START([START: Question Utilisateur + Image optionnelle]) --> Supervisor[🧭 Superviseur / Routeur]
    
    Supervisor -->|Intention: text_query| TextAgent[📄 Text Retriever Agent]
    Supervisor -->|Intention: visual_query| VisualAgent[🖼️ Visual & VLM Agent]
    Supervisor -->|Intention: hybrid_query| TextAgent
    Supervisor -->|Intention: general_query| Synthesis[🧠 Agent de Synthèse]
    
    TextAgent -->|Si hybrid_query| VisualAgent
    TextAgent -->|Sinon| Synthesis
    VisualAgent --> Synthesis
    
    Synthesis --> Validator[🛡️ Agent de Validation & Fact-Checking]
    
    Validator -->|passed ou itération >= 2| END([END: Réponse Finale & Sources])
    Validator -->|hallucination ou preuve insuffisante| Synthesis
    
    classDef nodeStyle fill:#EFF6FF,stroke:#3B82F6,stroke-width:2px;
    class Supervisor,TextAgent,VisualAgent,Synthesis,Validator nodeStyle;
```

### Rôle des Agents :
- 🧭 **Superviseur (`supervisor_node`) :** Analyse la question, détecte l'intention (`text_query`, `visual_query`, `hybrid_query`, `general_query`) et route la requête.
- 📄 **Agent Textuel (`text_retriever_node`) :** Interroge les fragments de texte dans ChromaDB via OpenCLIP.
- 🖼️ **Agent Visuel & VLM (`visual_retriever_node`) :** Retrouve les figures pertinentes dans ChromaDB et invoque le modèle de vision pour expliciter leur contenu technique.
- 🧠 **Agent de Synthèse (`synthesis_node`) :** Combine les preuves textuelles et les explications visuelles selon le pattern ReAct, avec citations obligatoires `[Nom.pdf, p. X]`.
- 🛡️ **Agent de Validation (`validator_node`) :** Vérifie la stricte conformité de la réponse aux sources extraites (détection des hallucinations).

---

## 📂 Structure du Répertoire

```
multi-agent-actv-3/
│
├── app.py                           # Point d'entrée Streamlit
├── requirements.txt                 # Dépendances validées
├── .env.example                     # Modèle de configuration des clés API
├── README.md                        # Documentation complète
│
├── core/                            # Configuration & logging centralisé
│   ├── config.py
│   └── logger.py
│
├── extraction/                      # Parsing PDF & découpage adapté à CLIP
│   ├── pdf_extractor.py             # Extraction PyMuPDF (texte & images par page)
│   └── text_splitter.py             # Chunks de 50-60 mots (limite 77 tokens CLIP)
│
├── embeddings/                      # Espace latent multimodal
│   └── clip_encoder.py              # Wrapper OpenCLIP ViT-B-32 normalisé L2
│
├── vectorstore/                     # Persistance ChromaDB & gestion anti-doublon SHA-256
│   ├── chroma_manager.py
│   └── indexer.py
│
├── llm/                             # Intégration LLM / VLM & Prompts système
│   ├── factory.py
│   └── prompts.py
│
├── agents/                          # Nœuds du graphe LangGraph
│   ├── state.py                     # Schéma typé AgentState
│   ├── supervisor.py
│   ├── text_agent.py
│   ├── visual_agent.py
│   ├── synthesis_agent.py
│   ├── validator_agent.py
│   └── graph.py                     # Compilation du StateGraph
│
├── ui/                              # Composants Streamlit & Pages interactives
│   ├── components.py
│   └── pages/
│       ├── 1_📊_Dashboard.py
│       ├── 2_📁_Documents.py
│       ├── 3_🔍_Recherche_Directe.py
│       ├── 4_💬_Chat_MultiAgent.py
│       ├── 5_🧠_Monitoring_Agents.py
│       └── 6_📈_Evaluation.py
│
├── data/
│   ├── pdfs/                        # Documents PDF
│   ├── images/                      # Figures extraites (.png)
│   └── chroma_db/                   # Base vectorielle persistante
│
└── tests/                           # Tests unitaires automatisés
    ├── test_extraction.py
    ├── test_embeddings.py
    ├── test_retrieval.py
    └── test_graph.py
```

---

## 🚀 Installation & Démarrage

### 1. Cloner ou ouvrir le projet
Ouvrez un terminal PowerShell dans le dossier du projet :
```powershell
cd c:\Users\PROBOOK2\Documents\multi-agent-actv-3
```

### 2. Configuration des clés API
Copiez le fichier `.env.example` en `.env` :
```powershell
cp .env.example .env
```
Éditez le fichier `.env` avec votre clé API :
```env
OPENAI_API_KEY=votre_cle_api_openai
DEFAULT_TEXT_MODEL=gpt-4o-mini
DEFAULT_VISION_MODEL=gpt-4o-mini
```

*(Note : Même en l'absence de clé API, le système intègre un mode de repli heuristique permettant d'exécuter l'indexation, la recherche vectorielle et les tests).*

### 3. Exécution des tests automatisés
Pour valider l'intégrité de l'extraction, des embeddings, de ChromaDB et de LangGraph :
```powershell
.venv\Scripts\python tests/test_extraction.py
.venv\Scripts\python tests/test_embeddings.py
.venv\Scripts\python tests/test_retrieval.py
.venv\Scripts\python tests/test_graph.py
```

### 4. Lancement de l'Application Streamlit
Lancez l'interface web avec la commande :
```powershell
.venv\Scripts\streamlit run app.py
```
L'application s'ouvre automatiquement dans votre navigateur à l'adresse : **`http://localhost:8501`**.

---

## 🎯 Scénario de Démonstration (Présentation / Soutenance)

Pour présenter le projet avec succès devant votre professeur (Pr. Mohamed Youssfi) :

1. **Étape 1 : Dashboard (`1_📊_Dashboard`)**
   - Montrer les métriques de la base vectorielle : 131 enregistrements (128 fragments de texte et 3 figures extraites).
   - Expliquer l'espace latent unifié à 512 dimensions d'OpenCLIP ViT-B-32.

2. **Étape 2 : Gestion Documentaire (`2_📁_Documents`)**
   - Montrer le calcul automatique du SHA-256 (`ce7fb1716484...`) garantissant la non-duplication.
   - Présenter la galerie des figures extraites (Figure 1 de la page 3, Figure 2 de la page 4).

3. **Étape 3 : Recherche Directe Multimodale (`3_🔍_Recherche_Directe`)**
   - Tester une requête texte : `"Scaled dot-product attention"` et observer les scores de similarité cosinus.
   - Tester la recherche par image en téléversant un schéma pour retrouver les figures similaires.

4. **Étape 4 : Chat Multi-Agent (`4_💬_Chat_MultiAgent`)**
   - Poser la question :  
     > *"Explique l'architecture globale du Transformer et montre la figure correspondante."*
   - Montrer l'activation synchronisée du Superviseur, de l'Agent Textuel, de l'Agent Visuel (VLM) et du Validateur.
   - Constater l'affichage de la réponse en français, des citations précises `[attention is all you need.pdf, p. 3]` et de la vignette de la Figure 1.

5. **Étape 5 : Monitoring des Agents (`5_🧠_Monitoring_Agents`)**
   - Présenter le diagramme Mermaid du workflow LangGraph.
   - Dérouler la timeline détaillée montrant la décision du Superviseur, les temps de réponse de chaque agent et l'audit du Validateur.

6. **Étape 6 : Évaluation (`6_📈_Evaluation`)**
   - Lancer la batterie de tests prédéfinie et afficher le tableau de bord avec le taux de rappel (Hit Rate) et la latence moyenne.

