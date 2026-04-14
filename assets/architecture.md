# System Architecture — Playlist Chaos AI

## How to export this as a PNG for your portfolio
1. Go to https://mermaid.live
2. Paste the diagram code below into the editor
3. Click **Export → PNG** and save as `architecture.png` in this folder

---

## System Diagram

```mermaid
flowchart TD
    %% ── Inputs ────────────────────────────────────────────────────────
    UserVibe(["👤 User\nDescribes a vibe\ne.g. 'late-night focus'"])
    UserSong(["👤 User\nAdds a new song\nto the library"])

    %% ── Guardrails ────────────────────────────────────────────────────
    subgraph GR["🛡️ GUARDRAILS  (guardrails.py)"]
        direction LR
        GV["validate_vibe_input()\nLength · content safety · blocked patterns"]
        GS["validate_song_input()\nTitle · artist · energy range · genre"]
    end

    %% ── Agentic Workflow ──────────────────────────────────────────────
    subgraph AGENT["🤖 AGENT  (ai_assistant.py)"]
        direction TB
        P["① PLAN\nGemini extracts structured preferences\nenergy range · genres · mood keywords"]
        R["② RETRIEVE  ◀ RAG\nEmbed vibe query + each song\nRank by cosine similarity\nReturn top-k relevant songs only"]
        A["③ ACT\nGemini generates playlist\nfrom retrieved subset only\n(not the full library)"]
        E["④ EVALUATE\nGemini self-scores playlist\n1–10 vs. original vibe"]
        RF["⑤ REFINE\nGemini revises weak picks\nbased on evaluator feedback"]

        P --> R --> A --> E
        E -->|"score < 7"| RF
        RF -->|"revised playlist"| A
    end

    %% ── RAG Retriever ─────────────────────────────────────────────────
    subgraph RETR["🔍 RETRIEVER  (retriever.py)"]
        direction TB
        ST["song_to_text()\nConvert metadata → text description"]
        EM["Gemini text-embedding-004\nEmbed vibe query + song texts"]
        CS["Cosine Similarity Ranking\nScore every song vs. query"]
        CA[("Embedding Cache\nAvoids re-embedding\nsame text twice")]

        ST --> EM --> CS
        EM <-.->|"cache hit/miss"| CA
    end

    %% ── Gemini API ────────────────────────────────────────────────────
    Gemini[("☁️ Gemini API\n────────────────\ngemini-2.0-flash\nGeneration\n────────────────\ntext-embedding-004\nRetrieval")]

    %% ── Rule-Based Logic ──────────────────────────────────────────────
    subgraph LOGIC["⚙️ PLAYLIST LOGIC  (playlist_logic.py)"]
        CL["classify_song()\nEnergy + genre keywords → Hype / Chill / Mixed"]
        BP["build_playlists()\nGroup songs into playlist tabs"]
    end

    %% ── Output & Display ──────────────────────────────────────────────
    subgraph OUT["📋 OUTPUT  (app.py)"]
        PL["Curated Playlist\ntitle · artist · per-song reason"]
        SC["AI Confidence Score\n1–10 with verdict"]
        RG["RAG Transparency Panel\ncosine score for every ranked song"]
        SL["Agentic Step Log\nPlan → Retrieve → Act → Evaluate\n(Refine if triggered)"]
        RP["Rule-Based Tabs\nHype / Chill / Mixed"]
    end

    %% ── Human Review ──────────────────────────────────────────────────
    HReview(["👤 Human Review\nUser reads playlist · scores · step log\nDecides to accept, refine vibe, or add songs"])

    %% ── Test Suite ────────────────────────────────────────────────────
    subgraph TESTS["🧪 TEST SUITE  (tests/)  — Automated Reliability Checks"]
        direction LR
        T1["test_guardrails.py\n20 tests\nInput safety · blocked patterns\ncontent filtering · edge cases"]
        T2["test_retriever.py\n14 tests\nRAG ranking · energy filter\ncache hits · edge cases"]
        T3["test_ai_assistant.py\n15 tests\nAgentic steps · refine trigger\nerror handling  (API mocked)"]
        T4["test_playlist_logic.py\n30 tests\nClassification · search · stats\nModule 1 regression cases"]
    end

    %% ── Logging ───────────────────────────────────────────────────────
    LOG[("📝 logs/app.log\nAll AI calls · retrieval results\nguardrail events · errors")]

    %% ── Data Flow ─────────────────────────────────────────────────────
    UserVibe -->|"raw text"| GV
    UserSong -->|"song dict"| GS

    GV -->|"❌ blocked"| UserVibe
    GV -->|"✅ valid"| P
    GS -->|"❌ blocked"| UserSong
    GS -->|"✅ valid"| CL

    P <-->|"generation calls"| Gemini
    A <-->|"generation calls"| Gemini
    E <-->|"generation calls"| Gemini
    RF <-->|"generation calls"| Gemini

    R <--> RETR
    RETR <-->|"embedding calls"| Gemini

    CL --> BP --> RP

    A --> PL
    E --> SC
    RETR --> RG
    AGENT --> SL

    PL & SC & RG & SL & RP --> HReview
    HReview -->|"new vibe or song"| UserVibe

    AGENT --> LOG
    RETR --> LOG
    GR --> LOG

    TESTS -.->|"validates"| GR
    TESTS -.->|"validates"| RETR
    TESTS -.->|"validates"| AGENT
    TESTS -.->|"validates"| LOGIC
```

---

## Reading the diagram

| Symbol | Meaning |
|--------|---------|
| Solid arrow `→` | Data flows at runtime |
| Dashed arrow `-.->` | Test suite covers this component |
| `◀ RAG` label | This step performs Retrieval-Augmented Generation |
| `👤 Human Review` | Point where a person inspects and decides on AI output |
| `🧪 TEST SUITE` | Automated reliability checks (79 tests, all mocked — no real API calls needed) |

## Key design decisions

**Why RAG instead of full-library prompting?**  
Passing all 22 songs to Gemini every time wastes context and lets irrelevant songs creep into the playlist. The retriever narrows the context window to the top-k semantically relevant songs before any generation call.

**Why a self-evaluation step?**  
The evaluator gives the agent a mechanism to catch low-quality outputs without human intervention. A score < 7 triggers a targeted refinement rather than a full restart.

**Why log everything?**  
`logs/app.log` records every AI call, retrieval result, and guardrail event so failures can be diagnosed without replaying the session. It also makes the system auditable.
