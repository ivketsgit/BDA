from topology_generator import Topology
from nodes_datastructure import Node
from parce_dataset import get_split_files

def run_algorithm(topology,max_iter = 10):
    # Warmup Training
    topology.train_mls_warmup()
    topology.update_parameters()
    print("Start Training")
    for it in range(max_iter):
        print(f"################# ITERATION {it} #################")
        topology.train_mls()
        topology.update_parameters()
    return topology

if __name__ == "__main__":
    amount_of_nodes = 10
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    
    # Flags to check which simulation you want to run
    fully_connected = True
    Star = False
    Ring = False
    Random = False
    Cluster = False

    if fully_connected:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_FULLY_CONNECTED_NETWORK()
        # Run the algorithm
        run_algorithm(topology,10)
    
    if Star:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_STAR_STRUCTURE()
        # Run the algorithm
        run_algorithm(topology,10)
    
    if Ring:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_RING_STRUCTURE()
        # Run the algorithm
        run_algorithm(topology,10)
    
    if Random:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_RANDOM_STRUCTURE()
        # Run the algorithm
        run_algorithm(topology,10)
    
    if Cluster:
        # Make the topology
        topology = Topology(amount_of_nodes, list_with_file_names)
        print("Making fully connected network")
        topology.make_CLUSTER_STRUCTURE()
        # Run the algorithm
        run_algorithm(topology,10)
