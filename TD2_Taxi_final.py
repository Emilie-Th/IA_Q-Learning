import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


def update_q_table(Q, sCur, a, r, sprime, alpha, gamma):
    """
    This function should update the Q function for a given pair of action-state
    following the q-learning algorithm, it takes as input the Q function, the pair action-state,
    the reward, the next state sprime, alpha the learning rate and gamma the discount factor.
    Return the same input Q but updated for the pair s and a.
    
    Q : table Q (nb_etats x nb_actions)
    sCur : état courant
    a : action prise dans l'état s
    r : récompense reçue
    sprime : nouvel état après l'action a
    alpha : learning rate
    gamma : discount factor
    """
    
    #On cherche à trouver la meilleur valeur de gain par rapport au nouvel état
    maxRewards=np.max(Q[sprime,:])
    
    #Mise à jour de Q(s,a)
    Q[sCur,a]=Q[sCur,a]+alpha*(r+gamma*maxRewards-Q[sCur,a])
    
    return Q
    


def epsilon_greedy(Q, s, epsilone):
    """
    This function implements the epsilon greedy algorithm.
    Takes as unput the Q function for all states, a state s, and epsilon.
    It should return the action to take following the epsilon greedy algorithm.
    """
    #Etape 1 : choisr entre exploitation(1) ou exploration(2)
    choix = np.random.choice([1, 2], p=[1-epsilone, epsilone]) 
    
    if (choix==1):
        return np.argmax(Q[s, :])
    else:
        #recupération du nombre de collone d'action depuis la matrice Q
        nbActions = Q.shape[1]
        #/!\ np.random() -> renvoie un flottant
        #    np.random.randint() -> renvoie un entier
        choixAction=np.random.randint(0,nbActions)
        return choixAction
        
        
def test_episode(env, Q, max_deplacement=200):
    
    nb_sucess=0
    for i in range (100):
        s, _ = env.reset()
        finish = False
        total_reward = 0
        steps = 0
    
        while (not finish) and (steps < max_deplacement):
            a = np.argmax(Q[s, :])
    
            # env.step() renvoie un tuple (structure)
            # _ -> permet d'ignarer la valeur 
            tupleRes = env.step(a)
            s = tupleRes[0]
            r = tupleRes[1]
            finish = tupleRes[2]
            info = tupleRes[4]
            total_reward += r
            steps += 1


        # Boolean pour vérifier la réussite
        success = (r == 20)
        if success:
            nb_sucess+=1

    return nb_sucess
    
  

# Actions possibles
"""
West = 0 
East = 1
North = 2
South = 3
Pickup = 4
DropOff = 5
Action=[West,East,North,South,Pickup,DropOff]

-> inutile car dans la matrice Q on peut récupérer toutes les collones qui corespondent au actions
"""

# Rewards possibles
R_correct=20
R_wrongLocalisation=-10
R_step=-1
# -> présent dans l'environnement


if __name__ == "__main__":
    #env = gym.make("Taxi-v3", render_mode="human")
    env = gym.make("Taxi-v3", render_mode=None)

    env.reset()
    #env.render()

#Tableau 2D
#Il est possible de créer un tableau 2D en utilisant une liste de listes au moyen de crochets imbriqués. Les listes internes correspondent à des lignes du tableau.
# Sera notre Q-tables
#ligne correspond au states et collone au action
    nb_state=env.observation_space.n
    nb_action=env.action_space.n
    
    print(nb_state)
    print(nb_action)
    Q = np.zeros([nb_state, nb_action])
    

    alpha = 0.01 # choose your own

    gamma = 0.8 # choose your own

    epsilon = 0.2 # choose your own

    n_epochs = 25000 # nombre d’épisodes d’apprentissage
    max_itr_per_epoch = 1000 # limite max de pas dans un épisode
    rewards = []

    

    for e in range(n_epochs):
        r = 0

        S, _ = env.reset()

        for _ in range(max_itr_per_epoch):
            A = epsilon_greedy(Q=Q, s=S, epsilone=epsilon)

            Sprime, R, done, _, info = env.step(A)

            r += R

            Q = update_q_table(
                Q=Q, sCur=S, a=A, r=R, sprime=Sprime, alpha=alpha, gamma=gamma
            )

            # Update state and put a stoping criteria
            
            # Mettre à jour l'état courant
            S = Sprime

            # Critére d'arret
            if done:
                break

        print("episode #", e, " : r = ", r)

        rewards.append(r)

    print("Average reward = ", np.mean(rewards))

    # plot the rewards in function of epochs

    print("Training finished.\n")

    
    """
    
    Evaluate the q-learning algorihtm
    
    """
    p_success=test_episode(env, Q)
    print("Le pourcentage de succès pour ce Q est : ", p_success)
    """
    test à 10000 epochs ->41%
    test à 15000 epochs -> 63%
    -> semble linéaire 
    test à 10000+150000 (devrais étre proche des 100%)-> 85%
    """

    env.close()
