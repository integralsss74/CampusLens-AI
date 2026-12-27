# Three-Minute Demo & Pitch Outline (Target: University Vice Chancellor)

- **0:00 – 0:30 | The Problem:** Universities publish hundreds of pages of curricula, exam rules, and admission handbooks. Students ask the same questions repeatedly, and staff spend hours locating the right clause.
- **0:30 – 1:15 | Live Demo (Grounded Answer):** Show CampusLens AI running locally. Ask about total credits or mandatory internships in the AICTE AI & DS Model Curriculum. Point to the exact `[Page X]` citation and expandable supporting passage.
- **1:15 – 1:45 | Live Demo (Safe Refusal):** Ask an unanswerable question (e.g., hostel mess fee). Show the assistant explicitly replying: *"The answer could not be found in the provided document."*
- **1:45 – 2:15 | Evaluation & Why On-Device Matters:** Briefly present the controlled baseline vs. improved experiment (`chunk_size` 500 vs. 1000) and explain that documents and queries stay on local infrastructure. Note honestly that production deployment still requires role-based access controls, security testing, and infrastructure sizing.
- **2:15 – 3:00 | Pilot Proposal:** Propose a 4-week pilot with one department (e.g., B.Tech AI & DS handbook + exam guidelines) measuring query deflection, citation accuracy, and student satisfaction.
