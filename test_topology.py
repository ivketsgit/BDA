from topology_generator import Topology
from parce_dataset import get_split_files

if __name__ == "__main__":
    # Input Parameter
    amount_of_nodes = 6
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")

    # Make the fully connected Network
    topology = Topology(amount_of_nodes, list_with_file_names)
    topology.make_FULLY_CONNECTED_NETWORK()
    topology.visualize_network()
    # topology.visualize_flow_path([0,1,2,3])
    print("test full")
    for node in topology.nodes:
        print(node)

    # Make the star structure
    topology = Topology(amount_of_nodes, list_with_file_names)
    topology.make_STAR_STRUCTURE()
    topology.visualize_network()
    print("test star")
    for node in topology.nodes:
        print(node)

    # Make the ring structure
    topology = Topology(amount_of_nodes, list_with_file_names)
    topology.make_RING_STRUCTURE()

    print("test ring")
    for node in topology.nodes:
        print(node)


    # Make the cluster Structure
    amount_of_nodes = 11
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    topology = Topology(amount_of_nodes, list_with_file_names)
    topology.make_CLUSTER_STRUCTURE([5,3],2)
    # topology.visualize_network()

    topology.visualize_flow_path([0,1,2,3])
    # print("test ring")
    # for node in topology.nodes:
    #     print(node)

        # Make the Random Structure
        # topology = Topology(amount_of_nodes, list_with_file_names)
        # topology.make_RANDOM_STRUCTURE(2)
        # topology.visualize_network()
        # print("test random")
        # for node in topology.nodes:
        #     print(node)