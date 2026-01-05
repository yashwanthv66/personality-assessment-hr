"""
Training data for personality assessment model

This module contains labeled training data for personality traits.
Each sample includes text responses and binary labels for 5 traits.

Labels: 0 = Low trait, 1 = High trait
Traits: Communication, Teamwork, Leadership, Problem-Solving, Emotional Stability
"""

TRAINING_DATA = [
    # High Communication, High Teamwork, Low Leadership, High Problem-Solving, High Emotional Stability
    {
        'text': 'I explained the technical concept by breaking it down into simple analogies. I worked closely with my team to gather their input and made sure everyone understood their roles. When we faced challenges, I analyzed the root cause systematically and proposed multiple solutions. Under pressure, I stayed calm and focused on finding solutions rather than dwelling on problems.',
        'labels': [1, 1, 0, 1, 1]
    },
    
    # High Communication, Low Teamwork, High Leadership, High Problem-Solving, Low Emotional Stability
    {
        'text': 'I presented my ideas clearly to stakeholders and convinced them of my approach. I prefer working independently as I can move faster that way. I took charge of the project direction and made key decisions. I solved the problem through analytical thinking and research. When criticized, I felt frustrated and it took me time to recover.',
        'labels': [1, 0, 1, 1, 0]
    },
    
    # Low Communication, High Teamwork, Low Leadership, Low Problem-Solving, High Emotional Stability
    {
        'text': 'I tried to explain but struggled to make it clear. I really enjoy collaborating with others and value team input. I usually follow others lead rather than taking charge. When problems arose, I asked for help from more experienced colleagues. I handle stress well and remain positive even in difficult situations.',
        'labels': [0, 1, 0, 0, 1]
    },
    
    # High Communication, High Teamwork, High Leadership, High Problem-Solving, High Emotional Stability
    {
        'text': 'I articulated the vision clearly and ensured everyone was aligned. I fostered strong collaboration and encouraged team members to contribute ideas. I motivated the team by recognizing their efforts and setting clear goals. I approached complex problems methodically, breaking them into manageable parts. During high-pressure situations, I maintained composure and helped keep team morale high.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    # Low Communication, Low Teamwork, Low Leadership, Low Problem-Solving, Low Emotional Stability
    {
        'text': 'I had difficulty explaining things and people often misunderstood me. I prefer working alone and find group work frustrating. I avoid taking leadership roles and prefer when others make decisions. When facing problems, I often feel overwhelmed and unsure how to proceed. Negative feedback really bothers me and affects my confidence significantly.',
        'labels': [0, 0, 0, 0, 0]
    },
    
    # High Communication, Low Teamwork, High Leadership, Low Problem-Solving, High Emotional Stability
    {
        'text': 'I communicated the strategy effectively to all stakeholders through presentations and reports. I work best when I can drive things independently without too much input from others. I stepped up to lead the initiative and made executive decisions. While I\'m good at seeing the big picture, details sometimes slip through. I take criticism constructively and don\'t let setbacks derail me.',
        'labels': [1, 0, 1, 0, 1]
    },
    
    # Low Communication, High Teamwork, High Leadership, High Problem-Solving, Low Emotional Stability
    {
        'text': 'Sometimes I struggle to express my thoughts clearly in meetings. I thrive in collaborative environments and value diverse perspectives. I rallied the team and delegated tasks effectively to achieve our goal. I systematically debugged the issue by testing different hypotheses. However, when things don\'t go as planned, I tend to get anxious and second-guess myself.',
        'labels': [0, 1, 1, 1, 0]
    },
    
    # Medium across all traits
    {
        'text': 'I explained the concept reasonably well though some aspects could have been clearer. I cooperate with team members and contribute to discussions. I can lead when needed but also comfortable following. I approach problems logically and usually find workable solutions. I manage stress fairly well though sometimes feel overwhelmed.',
        'labels': [0, 1, 0, 1, 0]
    },
    
    # Add more diverse training samples (30+ for better model performance)
    # High Leadership, Problem-Solving
    {
        'text': 'I took ownership of the failing project and restructured the entire approach. I identified the core issues through data analysis and implemented a systematic solution. I motivated team members by showing them the path forward and celebrating small wins. My communication ensured everyone understood the changes.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    # Low across most traits
    {
        'text': 'I wasn\'t sure how to explain it properly. Working in teams is challenging for me as I disagree with others frequently. I avoid leadership positions. Problems make me anxious and I struggle to find solutions. Criticism deeply affects me.',
        'labels': [0, 0, 0, 0, 0]
    },
    
    # More training samples for robustness...
    {
        'text': 'I used visual aids and examples to make complex information accessible. Collaboration with my team led to innovative solutions. I organized regular check-ins to keep everyone aligned. When obstacles appeared, I researched best practices and adapted our approach. Stress is manageable when I focus on solutions.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'My presentation was well-received and stakeholders understood the strategy. I coordinated effectively with cross-functional teams. I initiated the project and guided it to completion. Problem-solving comes naturally through logical analysis. I remain level-headed under pressure.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'I find it hard to convey my ideas verbally. Group work is okay but I don\'t actively participate much. I rarely volunteer for leadership. When stuck, I struggle to find solutions independently. Negative situations affect my mood significantly.',
        'labels': [0, 0, 0, 0, 0]
    },
    
    {
        'text': 'I documented everything clearly and communicated updates regularly. Team collaboration was essential to our success. I stepped up when leadership was needed. I diagnosed the problem by eliminating possibilities systematically. Stressful situations are learning opportunities for me.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'Communication isn\'t my strong suit and I often remain quiet. I work better independently than in teams. I follow rather than lead. Complex problems overwhelm me. Criticism makes me doubt myself.',
        'labels': [0, 0, 0, 0, 0]
    },
    
    # Add more varied samples
    {
        'text': 'I tailored my communication style to my audience ensuring clarity. Teamwork allowed us to leverage diverse strengths. I inspired others by example and clear direction. I broke down the complex issue into solvable components. I maintained emotional balance throughout challenges.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'I wrote detailed documentation to help others understand. Working with the team was productive and rewarding. When no one took charge, I organized the effort. I researched multiple solutions before deciding. I handle setbacks without losing focus.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'I struggle with public speaking and presenting ideas. I prefer solo work over collaboration. I avoid responsibility and decision-making. When problems arise, I wait for others to solve them. Stress and pressure really get to me.',
        'labels': [0, 0, 0, 0, 0]
    },
    
    {
        'text': 'I facilitated effective communication between departments. I built strong relationships with team members. I mentored junior colleagues and led by example. I used analytical thinking to resolve technical challenges. I stay positive and resilient during difficulties.',
        'labels': [1, 1, 1, 1, 1]
    },
    
    {
        'text': 'Explaining things clearly is difficult for me. I find team dynamics complicated and prefer working alone. I let others take the lead. Problem-solving isn\'t my strength. Negative feedback impacts me heavily.',
        'labels': [0, 0, 0, 0, 0]
    }
]

def get_training_data():
    """
    Returns training data in format suitable for scikit-learn
    
    Returns:
        X: List of text samples
        y: List of label arrays (multi-label)
    """
    X = [sample['text'] for sample in TRAINING_DATA]
    y = [sample['labels'] for sample in TRAINING_DATA]
    return X, y