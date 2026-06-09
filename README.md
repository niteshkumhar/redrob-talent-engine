# Redrob Talent Matching Engine

A multi-stage semantic ranking pipeline built for the Redrob Intelligent Candidate Discovery Challenge. This engine moves away from rigid keyword matching to focus on candidate engineering trajectory, core systems experience, and real-time platform availability signals.

## System Overview

- **Semantic Vector Layer:** Uses `BAAI/bge-small-en-v1.5` dense embeddings via the `sentence-transformers` library to match deep contextual candidate profiles against the job description's underlying structural intent.
- **Rule-Based Filtering:** Automatically penalizes and drops candidates whose histories show pure academic research background or exclusive IT consulting experience based on hard criteria.
- **Engagement Scoring:** Adjusts final rankings by applying dynamic weights based on recruiter response rates and platform login frequency metrics.

## Setup Instructions

1. Clone this repository and navigate to the project directory.

2. Initialize and activate a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate

3. Install dependencies:
   ```bash
   pip install -r requirements.txt

4. Run the matching pipeline script to compile submission rankings:   
   ```bash
   python src/match_engine.py
