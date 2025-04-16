from topology_generator import Topology
from parce_dataset import get_split_files

amount_of_nodes = 6
list_with_file_names = get_split_files("healthcare_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")

topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_FULLY_CONNECTED_NETWORK()

print("test full")
for node in topology.nodes:
    print(node)

topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_STAR_STRUCTURE()

print("test star")
for node in topology.nodes:
    print(node)

topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_RING_STRUCTURE()

print("test ring")
for node in topology.nodes:
    print(node)

topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_RANDOM_STRUCTURE(2)

print("test random")
for node in topology.nodes:
    print(node)





amount_of_nodes = 11
list_with_file_names = get_split_files("healthcare_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
topology = Topology(amount_of_nodes, list_with_file_names)
topology.make_CLUSTER_STRUCTURE([5,3],2)

print("test cluster")
for node in topology.nodes:
    print(node)

print("test cluster")