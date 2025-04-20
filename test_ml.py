import matplotlib.pyplot as plt
from topology_generator import Topology
from nodes_datastructure import Node
from parce_dataset import get_split_files

def run_algorithm(topology,max_iter = 10):
    # Warmup Training
    topology.train_mls_warmup()
    topology.update_parameters()
    scores = []
    print("Start Training")
    best_score = 0
    for it in range(max_iter):
        print(f"################# ITERATION {it} #################")
        # Train on the local data
        topology.train_mls()
        # Get the average score
        avg_score = topology.get_avg_score()
        if avg_score > best_score:
            topology.update_parameters()
            best_score = avg_score
            scores.append(avg_score)
        else:
            continue
        
    return scores

if __name__ == "__main__":
    amount_of_nodes = 50
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    
    # Flags to check which simulation you want to run
    fully_connected = True
    Star = True
    Ring = True
    Random = True
    Cluster = True
    iterations = 100
    if fully_connected:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_FULLY_CONNECTED_NETWORK()
        # Run the algorithm
        scores = run_algorithm(topology,iterations)
        plt.plot(range(len(scores)),scores, '-o')
        plt.title("Fully Connected Topology")
        plt.xlabel('Iteration')
        plt.ylabel('Accuracy')
        plt.savefig('results/fully_connected.png')
        plt.grid()
        plt.show()
    
    if Star:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making Star network")
        topology.make_STAR_STRUCTURE()
        # Run the algorithm
        scores = run_algorithm(topology,iterations)
        plt.plot(range(len(scores)),scores, '-o')
        plt.title("Star Topology")
        plt.xlabel('Iteration')
        plt.ylabel('Accuracy')
        plt.savefig('results/Star.png')
        plt.grid()
        plt.show()
    
    if Ring:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making Ring network")
        topology.make_RING_STRUCTURE()
        # Run the algorithm
        scores = run_algorithm(topology,iterations)
        plt.plot(range(len(scores)),scores, '-o')
        plt.title("Ring Topology")
        plt.xlabel('Iteration')
        plt.ylabel('Accuracy')
        plt.savefig('results/Ring.png')
        plt.grid()
        plt.show()
    
    if Random:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making Random network")
        topology.make_RANDOM_STRUCTURE(2)
        # Run the algorithm
        scores = run_algorithm(topology,iterations)
        plt.plot(range(len(scores)),scores, '-o')
        plt.title("Random Topology")
        plt.xlabel('Iteration')
        plt.ylabel('Accuracy')
        plt.savefig('results/Random.png')
        plt.grid()
        plt.show()
    
    if Cluster:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making Cluster network")
        topology.make_CLUSTER_STRUCTURE([5,3],2)
        # Run the algorithm
        scores = run_algorithm(topology,iterations)
        plt.plot(range(len(scores)),scores, '-o')
        plt.title("Cluster Topology")
        plt.xlabel('Iteration')
        plt.ylabel('Accuracy')
        plt.savefig('results/Cluster.png')
        plt.grid()
        plt.show()
