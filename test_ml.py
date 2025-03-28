from topology_generator import Topology
from nodes_datastructure import Node
from parce_dataset import get_split_files

amount_of_nodes = 6
list_with_file_names = get_split_files("healthcare_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
#list_with_file_names = ["dummy"] * amount_of_nodes

topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_FULLY_CONNECTED_NETWORK()

start_node = topology.nodes[0]

start_node.train_ml()