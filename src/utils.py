def attention_score(state):
    mapping = {
        "focused": 90,
        "drifting": 60,
        "overloaded": 30,
        "idle": 10
    }
    return mapping.get(state, 0)
