#Yahtzee ML project - Gym environment 
#Jack Thompson
#02/09/2025

#-------Imports-------
from typing import Optional
from venv import create
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np


#----------Create the environment-----------
class YahtzeeEnv(gym.Env):

    def __init__(self):

        # Create internal stores for categories, roll number, and dice (+ dice metrics)
        self.categories = np.ones(13, dtype=np.int32) * -1
        self.roll_count = 1
        self.dice = np.ones(5, dtype=np.int32)
        self.dice_copy = 6
        self.dice_sum = 0
        self.till_bonus = 0
        self.np_random, _ = gym.utils.seeding.np_random(None)  # Always initialize random seed

        #Create observation space. 
        #Format [13 categories, roll number, 5 dice values, number of values, dice sum, score remaining till bonus]
        self.observation_space = gym.spaces.Dict({
            "Categories": gym.spaces.Box(low=-1, high=100, shape=(13,), dtype=np.int32),
            "Roll_Count": gym.spaces.Discrete(4),
            "Dice": gym.spaces.Box(low=1, high=6, shape=(5,), dtype=np.int32),
            "Dice_copies":gym.spaces.Discrete(5),
            "Dice_sum": gym.spaces.Discrete(30),
            "Till_bonus": gym.spaces.Discrete(64)
        })

        #Create action space. Format [5 dice to rereoll flag (will immediately override category selection), which category index will be selected and filed]
        self.action_space = gym.spaces.MultiDiscrete([2, 2, 2, 2, 2, 13])
    
    def _get_obs(self):
        #calculate additional observation pieces
        self.dice_copy = len(set(self.dice))    #calculate number of different dice values
        self.dice_sum = sum(self.dice)          #calculate total sum of all 5 dice
        self.till_bonus = 63 - np.sum(self.categories[:6][self.categories[:6] >= 0])


        #return current observations of categories and dice
        return{"Categories":self.categories,
               "Roll_Count":self.roll_count,
               "Dice":np.sort(self.dice),
               "Dice_copies":self.dice_copy,
               "Dice_sum":self.dice_sum,
               "Till_bonus":self.till_bonus}
    
    def _get_info(self):
        # Calculate the sum of all filled categories
        cat_score = np.sum(self.categories[self.categories >= 0])
        # Calculate the sum of the upper section (categories 0-5)
        upper_score = np.sum(self.categories[:6][self.categories[:6] >= 0])
        # Award bonus if upper section score is at least 63
        bonus = 35 if upper_score >= 63 else 0
        return {"Score": int(cat_score + bonus)}
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)  # Only reseed if seed is given

        #Set all catergories values to unfilled (-1), roll number to 1, and roll initial dice
        self.categories = np.ones(13, dtype=np.int32) * -1
        self.roll_count = 1
        self.dice = self.np_random.integers(1, 7, size=5, dtype=np.int32)

        #prepare and return environment observations and information
        observation = self._get_obs()
        info = self._get_info()
        return(observation,info)
    
    def check_for_reroll(self, action):
        scoring = True
        for die in range(5):
                if action[die] == 1:
                    self.dice[die] = self.np_random.integers(1, 7)  #reroll specified die
                    #indicate that scoring will not occur since dice have been rolled
                    scoring = False

        #---OVERRIDE REROLLS - FOR TO PROVE INITIAL LEARNING
        scoring = True
        #--------------

        return(scoring)
    
    def score_category(self,idx):
        #score before current action
        prior = self._get_info()["Score"]

        #If scoring is required, score current dice if valid
        if self.categories[idx] >= 0:    #Checks if category is filled (UNUSED GIVEN ACTION-.,l bnw2MASKING BUT KEPT IN CASE OF CHANGES)
            reward = -50
            terminated = False
            truncated = True
            return(terminated,truncated,reward)
        
        #If category is unfilled, fill it according to Yahtzee scoring
        match idx:
            case 0:
                #count all instances of die = 1 
                self.categories[0] = np.count_nonzero(self.dice == 1)
            case 1:
                #count all instances of die = 2 
                self.categories[1] = np.count_nonzero(self.dice == 2)*2
            case 2:
                #count all instances of die = 3
                self.categories[2] = np.count_nonzero(self.dice == 3)*3
            case 3:
                #count all instances of die = 4 
                self.categories[3] = np.count_nonzero(self.dice == 4)*4
            case 4:
                #count all instances of die = 5 
                self.categories[4] = np.count_nonzero(self.dice == 5)*5
            case 5:
                #count all instances of die = 6 
                self.categories[5] = np.count_nonzero(self.dice == 6)*6
            case 6:
                #check for 3 of a kind
                for die in range(0,2):
                    if (np.count_nonzero(self.dice == self.dice[die])>=3):
                        self.categories[6] = np.sum(self.dice)
                        break
                #otherwise assign 0
                self.categories[6] = 0
            case 7:
                #check for 4 of a kind
                for die in range(0,1):
                    if (np.count_nonzero(self.dice == self.dice[die])>=4):
                        self.categories[7] = np.sum(self.dice)
                        break
                #otherwise assign 0
                self.categories[7] = 0
            case 8:
                #check for full house
                self.dice = np.sort(self.dice)
                if ((self.dice[0] == self.dice[2]) and (self.dice[3]==self.dice[4])) or ((self.dice[0] == self.dice[1]) and (self.dice[2]==self.dice[4])):
                    self.categories[8] = 25
                else:
                    self.categories[8] = 0
            case 9:
                #check for small straight
                self.dice = np.sort(self.dice)
                consec_count = 0
                for die in range(1,4):
                    if self.dice[die] - self.dice[die-1] == 1:  #if consecutive, add to count
                        consec_count += 1
                #score if valid
                if consec_count >= 3:
                    self.categories[9] = 30
                else:
                    self.categories[9] = 0
            case 10:
                #check for large straight
                self.dice = np.sort(self.dice)
                consec = True
                for die in range(1,4):
                    if self.dice[die] - self.dice[die-1] != 1:  #if 2 dice are not consecutive, set flag to false
                        consec = False
                #Score if valid
                if consec:
                    self.categories[10] = 40
                else:
                    self.categories[10] = 0
            case 11:
                #check for yahtzee
                if np.count_nonzero(self.dice == self.dice[0])==5:
                    self.categories[11] = 50
                else:
                    self.categories[11] = 0
            case 12:
                #sum dice for chance
                self.categories[12] = np.sum(self.dice)
            case _:
                #Throw error
                raise Exception("Invalid category provided")
        
        #check if termination condition has been met (all categories have been filled out)
        if np.count_nonzero(self.categories==-1)==0:
            #game has ended
            reward = self._get_info()["Score"] - prior
            terminated = True
            truncated = False
        else:
            #game has not yet finished, reward is improvement in overall score
            reward = self._get_info()["Score"] - prior
            terminated = False
            truncated = False

        return(terminated,truncated,reward)
    
    def step(self, action):
        #Check for dice reroll. Check it is allowed (roll_count < 3) and which ones to reroll
        scoring = True
        if self.roll_count < 3:
            scoring = self.check_for_reroll(action)
        
        if scoring == False:
            #increment roll count
            self.roll_count += 1

            #indicate round has not yet ended
            reward = 0
            terminated = False
            truncated = False
        else:
            #If scoring is required, score current dice if valid
            idx = int(action[5])
            terminated,truncated,reward = self.score_category(idx)
                    
            #reset roll count and randomise all dice for the next round
            self.roll_count = 1
            self.dice = self.np_random.integers(1,7,size=5,dtype=np.int32)
            
        #take updated state observations
        observation = self._get_obs()
        info = self._get_info()

        #return values
        return observation, reward, terminated, truncated, info
    

# Register the environment to use gym.make()
gym.register(
    id="gymnasium_env/Yahtzee-v0",
    entry_point=YahtzeeEnv,
    max_episode_steps=300,  # Prevent infinite episodes
)

if __name__ == "__main__":
    #Check environment for errors
    test_env = gym.make("gymnasium_env/Yahtzee-v0")
    try:
        check_env(test_env.unwrapped)
        print("No issues with environment detected")
    except Exception as e:
        print(f"Environment has issues: {e}")

    print("---------------Checks Completed-------------")
