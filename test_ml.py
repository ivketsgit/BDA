from topology_generator import Topology
from nodes_datastructure import Node
from parce_dataset import get_split_files

if __name__ == "__main__":
    amount_of_nodes = 2
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    # Make the topology
    topology = Topology(amount_of_nodes, list_with_file_names)
    print("Making fully connected network")
    topology.make_FULLY_CONNECTED_NETWORK()
    # Warmup Training
    print("Start Training Warmup")
    topology.train_mls_warmup()
    topology.update_parameters()
    # Actual Training
    print("Start Training")
    topology.train_mls()
    topology.update_parameters()
    # topology.train_mls()
    # topology.update_parameters()
    # topology.train_mls()
    # topology.update_parameters()
    # topology.train_mls()