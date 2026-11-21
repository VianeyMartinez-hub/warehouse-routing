#function to calculate Manhattan distance between two points
def manhattan_distance(p1,p2):
    #unpacking p1 and p2
    p1_x,p1_y= p1
    p2_x,p2_y= p2
    #calculating Manhattan distance
    return abs(p1_x-p2_x)+abs(p1_y-p2_y)

def get_current_goal(obs):
    package_position=obs[2:4]
    delivery_position=obs[4:6]
    carrying=obs[6]
    if carrying:
        return delivery_position
    return package_position

def calculate_shaping_reward(obs,next_obs,gamma,terminated=False):
    #get current position of forklift
    current_position=obs[0:2]
    #current goal depends on whether forklift is carrying a package
    current_goal=get_current_goal(obs)

    #get next position of forklift
    next_position = next_obs[0:2]
    #next goal depends on whether forklift is carrying a package
    next_goal = get_current_goal(next_obs)

    #calculate Manhattan distance from current and next position to their goals
    current_distance=manhattan_distance(current_position,current_goal)
    next_distance=manhattan_distance(next_position,next_goal)

    #calculate potential shaping reward
    current_potential=-current_distance
    #if next state is terminal, the potential is zero,else negative of distance to goal
    if terminated:
        next_potential = 0
    else:
        next_potential=-next_distance

    #reward shaping formula : F(s,a,s')=gamma*phi(s')-phi(s)
    reward=gamma*next_potential - current_potential
    
    return reward

 
#testing manhattan_distance
#print(manhattan_distance((0,0),(0,4)))
#print(manhattan_distance((1,2),(4,6)))
#print(manhattan_distance((2,2),(2,2)))
