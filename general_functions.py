# These functions require libraries available in PsychoPy
# Create a pseudo-random sequence of items with no immediate repeats
def create_no_repeat_sequence(items, repetitions):
    """Create a sequence by repeating items without 1-back repeats"""
    if repetitions == 1:
        shuffle(items)
        return items.copy()
    
    # Start with first shuffled block
    shuffle(items)
    result = items.copy()
    
    # Add remaining blocks avoiding 1-back repeats
    for _ in range(repetitions - 1):
        while True:
            shuffle(items)
            if result[-1] != items[0]:
                result = np.concatenate([result, items])
                break
    
    return result

# This function calculates a threshold based on reaction times for implementing performance-contingent reward
def calculate_threshold(accumulator, rt_thresh, default_thresh=2000):
    """Calculate threshold based on accumulator data."""
    if len(accumulator) > 2:
        return np.percentile(np.array(accumulator), rt_thresh)
    elif len(accumulator) == 0:
        return default_thresh
    else:
        return accumulator[0]

# This function sets feedback variables based on accuracy, color, trial condition, and reaction time
def set_feedback_variables(acc, curr_color, trial_cond, target_resp_rt,
                           loColor, hiColor,
                           numRpt_thresh, numSwt_thresh, lettRpt_thresh, lettSwt_thresh,
                           no_reward=False):
    """
    Set feedback variables based on accuracy, color, trial condition, and reaction time.    
    Parameters:
    acc: -1, 0, or 1
    curr_color: loColor or hiColor
    trial_cond: 'numRpt', 'numSwt', 'lettRpt', or 'lettSwt'
    target_resp_rt: reaction time (float)
    loColor, hiColor: color values for comparison
    *_thresh: threshold values for each trial condition
    no_reward: Boolean, if True returns "Correct"/"Incorrect" instead of points
    """
    # Determine the appropriate threshold based on trial_cond
    threshold_map = {
        'numRpt': numRpt_thresh,
        'numSwt': numSwt_thresh,
        'lettRpt': lettRpt_thresh,
        'lettSwt': lettSwt_thresh
    }
    current_threshold = threshold_map.get(trial_cond)
    if current_threshold is None:
        current_threshold = 1.0
    
    # Handle no-reward condition
    if no_reward:
        if acc == 1:
            feedback_result = "Correct"
        else:  # acc == 0 or acc == -1
            feedback_result = "Incorrect"
        
        # Set appropriate feedback codes for no-reward condition
        if acc == -1:
            fbackCode = 100  # No response code for no-reward
            fback_cond = "noResp_noReward"
        elif acc == 0:
            fbackCode = 101 # Error code for no-reward
            fback_cond = "error_noReward"
        elif acc == 1:
            fbackCode = 102  # Correct code for no-reward
            fback_cond = "correct_noReward"
            
        return feedback_result, fback_cond, fbackCode
    
    # Original reward-based logic
    if acc == -1:
        points_trial = 0
        fbackCode = 105
        fback_cond = "noResp"
    elif acc == 0:
        points_trial = 0
        fbackCode = 106
        fback_cond = "error"
    elif acc == 1:
        # Determine points based on color and reaction time
        if curr_color == loColor:
            if target_resp_rt < current_threshold:
                points_trial = 2
                fbackCode = 110
                fback_cond = "fast_lo"
            else:
                points_trial = 1
                fbackCode = 111
                fback_cond = "slow_lo"
        elif curr_color == hiColor:
            if target_resp_rt < current_threshold:
                points_trial = 20
                fbackCode = 112
                fback_cond = "fast_hi"
            else:
                points_trial = 10
                fbackCode = 113
                fback_cond = "slow_hi"
    
    return points_trial, fback_cond, fbackCode