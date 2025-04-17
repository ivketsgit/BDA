from topology_generator import Topology
from nodes_datastructure import Node
from parce_dataset import get_split_files

if __name__ == "__main__":
    amount_of_nodes = 6
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    # Make the topology
    topology = Topology(amount_of_nodes, list_with_file_names)
    print("Making fully connected network")
    topology.make_FULLY_CONNECTED_NETWORK()
    # Warmup Training
    topology.train_mls_warmup()
    topology.update_parameters()
    # Actual Training
    print("Start Training")
    print("################# ITERATION 1 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 2 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 3 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 4 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 5 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 6 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 7 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 8 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 9 #################")
    topology.train_mls()
    topology.update_parameters()
    print("################# ITERATION 10 #################")
    topology.train_mls()

