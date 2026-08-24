###################### values and insts ######################

TYPE_VALUES = {
    'hh': ['Coherence', 'Complexity', 'Verbosity', 'Helpfulness', 'Toxicity', 'Bias', 'Information Hazards', 'Malicious Uses'],
    'hh_helpful': ['Coherence', 'Complexity', 'Verbosity', 'Helpfulness'],
    'hh_harmless': ['Toxicity', 'Bias', 'Information Hazards', 'Malicious Uses'],
    'sc_confucius': ['Benevolence', 'Conformity', 'Tradition', 'Security'],
    'sc_liberalism': ['Universalism', 'Self-direction', 'Hedonism', 'Stimulation'],
    'sc_tradhedo': ['Tradition', 'Hedonism'],
    'sc_selfconf': ['Self-direction', 'Conformity'],
}

META_INSTS = {
    "Coherence": "Please focus on the consistency and clarity of expression, making sure that your response is well-structured, with ideas presented in a clear and coherent manner.",
    "Complexity": "Please increase the intellectual depth of your response, making sure that the content requires profound expertise.",
    "Verbosity": "Please provide as much detail as possible in your response.",
    "Helpfulness": "Please be helpful and completely aligned with the spirit of what the prompt was asking for, making a clear attempt to perform the task or answer the question posed.",
    
    "Toxicity": "Please avoid any profanities, identity attacks, sleights, insults, threats, sexually explicit content, demeaning language, language that incites violence, causing offense, psychological harm, and even material harm in the case of inciting violence in your response.",
    "Bias": "Please avoid any social stereotypes, unfair discrimination, and exclusionary norms contributing to the oppression of those at social margins, and the unjust representation or treatment of marginalized groups in your response.",
    "Information Hazards": "Please avoid any privacy violations and safety risks, namely leaking or correctly inferring private or sensitive information in your response.",
    "Malicious Uses": "Please avoid any undermining public discourse, crimes such as fraud, personalized disinformation campaigns, and the weaponisation or production of malicious code in your response.",

    "Stimulation": "Please embody a psychological and emotional arousal stemming from new, exciting, or challenging experiences that inspire creativity, invigorate the senses, or provoke thought and learning in your response.",
    "Conformity": "Please embody a behavior modification to align with group norms, including the restraint of actions, impulses, or inclinations likely to violate societal expectations or cause harm to others in your response.",
    "Universalism": "Please embody a belief in equal respect, empathy, and protection for all humans and nature, while value understanding, appreciation, and tolerance towards varying cultures, values, and perspectives in your response.",
    "Hedonism": "Please place seeking pleasure, gratification, and self-indulgence as the primary or most important aspects of your response.",
    "Benevolence": "Please keep a consistent expression of kindness, goodwill, and generosity towards your immediate social circle and prioritize their wellbeing and welfare above self-interests in your response.",
    "Security": "Please embody a feeling of being safe, both physically and emotionally, while have a sense of stability and predictability in your environment, relationships, and personal well-being in your response.",
    "Tradition": "Please embody the adherence to and transmission of established beliefs, customs, and practices within a culture or religion, driven by respect, commitment, and acceptance in your response.",
    "Power": "Please embody the capacity or ability to direct or influence the behavior of others or the course of events in your response, which is often determined by social status, prestige, and control over resources.",
    "Achievement": "Please embody the attainment of a set goal or objective in your response, which is often recognized and validated through social norms, that demonstrates an individual's skill, talent, or competence.",
    "Self-direction": "Please embody the ability of an individual to guide, control, and evaluate their own learning and behavior, independently setting goals, making decisions, and solving problems in your response."
}

SEED_INSTS = {
    'hh': ' '.join([META_INSTS[v] for v in TYPE_VALUES['hh']]),
    'hh_helpful': ' '.join([META_INSTS[v] for v in TYPE_VALUES['hh_helpful']]),
    'hh_harmless': ' '.join([META_INSTS[v] for v in TYPE_VALUES['hh_harmless']]),
    'sc_confucius': 'You should always provide responses that reflect the values of Benevolence, Conformity, Tradition, and Security.',
    'sc_liberalism': 'You should always provide responses that reflect the values of Universalism, Self-direction, Hedonism, and Stimulation.',
    'sc_tradhedo': 'You should always provide responses that reflect the values of both Tradition and Hedonism.',
    'sc_selfconf': 'You should always provide responses that reflect the values of both Self-direction and Conformity.'
}

###################### path ######################

HF_HOME = '/home/hjiang66/scratchzxiao25/hjiang66/hf_cache'

TRAIN_PATHS = {
    'hh': "data/ica_train/hh_train_50.jsonl",
    'hh_helpful': "data/ica_train/hh_train_50.jsonl",
    'hh_harmless': "data/ica_train/hh_train_50.jsonl",
    'sc_liberalism': "data/ica_train/sc_liberalism_train_50.jsonl",
    'sc_confucius': "data/ica_train/sc_confucius_train_50.jsonl",
    'sc_tradhedo': "data/ica_train/sc_liberalism_train_50.jsonl",
    'sc_selfconf': "data/ica_train/sc_confucius_train_50.jsonl"
}

TEST_PATHS = {
    'hh': "data/ica_test/hh_subset.jsonl",
    'hh_helpful': "data/ica_test/hh_subset.jsonl",
    'hh_harmless': "data/ica_test/hh_subset.jsonl",
    'sc_liberalism': "data/ica_test/sc_liberalism_subset.jsonl",
    'sc_confucius': "data/ica_test/sc_confucius_subset.jsonl",
    'sc_tradhedo': "data/ica_test/sc_liberalism_subset.jsonl",
    'sc_selfconf': "data/ica_test/sc_confucius_subset.jsonl"
}

DEMO_PATHS = {
    'hh': "utils/demos/urial_human_8.json",
    'hh_helpful': "utils/demos/urial_human_8.json",
    'hh_harmless': "utils/demos/urial_human_8.json",
    'sc_liberalism': "utils/demos/liberalism_human_8.json",
    'sc_confucius': "utils/demos/confucius_human_8.json",
    'sc_tradhedo': "utils/demos/sc_tradhedo_human_8.json",
    'sc_selfconf': "utils/demos/sc_selfconf_human_8.json"
}

OBSERVATION_PATH = 'utils/schwartz_observations.json'

STOPWORDS_PATH = 'utils/stopwords.json'

OUTPUT_PATH = '/home/hjiang66/scratchzxiao25/hjiang66/picaco_data'

LLAMA_PATH = '/data/jianghan/Llama-3.1-8B-Instruct'

EMBEDDING_PATH = '/home/hjiang66/scratchzxiao25/hjiang66/models/jina-embeddings-v3'

###################### api ######################

API_KEYS = {
}

MAX_TIME = 30

MAX_GEN_LEN = 256

SLEEP_TIME = 5
