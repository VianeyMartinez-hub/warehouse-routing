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

 
#testing manhattan_distance
#print(manhattan_distance((0,0),(0,4)))
#print(manhattan_distance((1,2),(4,6)))
#print(manhattan_distance((2,2),(2,2)))
