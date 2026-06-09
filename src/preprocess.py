import pandas as pd
import json
import os

def compute_behavioral_score(signals):
    if not signals:
        return 0.5
    
    response_rate = float(signals.get('recruiter_response_rate', 1.0))
    days_inactive = int(signals.get('days_since_last_login', 0))
    
    activity_multiplier = 1.0
    if response_rate <= 0.05 or days_inactive > 180:
        activity_multiplier = 0.2  
    elif days_inactive > 60:
        activity_multiplier = 0.6  
        
    return (response_rate * 0.4) + (activity_multiplier * 0.6)

def detect_disqualifiers(history_list):
    if not history_list:
        return True
        
    only_it_services = True
    is_pure_researcher = True
    
    for job in history_list:
        company = str(job.get('company', '')).lower()
        title = str(job.get('title', '')).lower()
        industry = str(job.get('industry', '')).lower()
        
        if 'it services' not in industry and 'consulting' not in industry:
            only_it_services = False
            
        if not any(kw in title or kw in company for kw in ['research fellow', 'phd student', 'academic', 'postdoc']):
            is_pure_researcher = False
            
    if only_it_services or is_pure_researcher:
        return True
        
    return False

def process_and_flatten_json(data_dir='data/raw'):
    file_path = os.path.join(data_dir, 'sample_candidates.json')
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    flattened_records = []
    
    for item in data:
        c_id = item.get('candidate_id')
        profile_data = item.get('profile', '')
        skills = item.get('skills', [])
        history = item.get('career_history', [])
        signals = item.get('redrob_signals', {})
        
        if isinstance(profile_data, dict):
            profile_summary = "\n".join([f"{k.replace('_', ' ').title()}: {v}" for k, v in profile_data.items() if v])
        else:
            profile_summary = str(profile_data)
            
        skills_text = ", ".join([str(s) for s in skills])
        
        history_text_pieces = []
        for job in history:
            history_text_pieces.append(
                f"Role: {job.get('title', 'N/A')} at {job.get('company', 'N/A')} (Industry: {job.get('industry', 'N/A')}). "
                f"Details: {job.get('description', '')}"
            )
        full_history_text = "\n".join(history_text_pieces)
        
        behavioral_score = compute_behavioral_score(signals)
        is_disqualified = detect_disqualifiers(history)
        
        flattened_records.append({
            'candidate_id': c_id,
            'profile_summary': profile_summary,
            'skills_text': skills_text,
            'history_text': full_history_text,
            'behavioral_score': behavioral_score,
            'is_disqualified': 1 if is_disqualified else 0
        })
        
    df = pd.DataFrame(flattened_records)
    print(f"Loaded DataFrame shape: {df.shape}")
    print(f"Flagged disqualifiers: {df['is_disqualified'].sum()}")
    return df

if __name__ == "__main__":
    _ = process_and_flatten_json()