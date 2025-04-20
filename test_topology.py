from topology_generator import Topology
from parce_dataset import get_split_files

if __name__ == "__main__":
    # Input Parameter
    amount_of_nodes = 6
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    small_instances = True
    if small_instances:
        # Make the fully connected Network
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_FULLY_CONNECTED_NETWORK()
        topology.visualize_network(filename='img/fully_connected_6')
        topology.visualize_information_flow(1, 'Animation/fully_connected_6.gif')
        print("test full")
        for node in topology.nodes:
            print(node)

        # Make the star structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_STAR_STRUCTURE()
        topology.visualize_network(filename='img/star_6.png')
        topology.visualize_information_flow(1,'Animation/star_6.gif')
        print("test star")
        for node in topology.nodes:
            print(node)

        # Make the ring structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_RING_STRUCTURE()
        topology.visualize_network(filename='img/ring_6.png')
        topology.visualize_information_flow(1,'Animation/ring_6.gif')
        print("test ring")
        for node in topology.nodes:
            print(node)


        # Make the cluster Structure --> not possible for small instances
        # topology = Topology(amount_of_nodes, list_with_file_names)
        # topology.make_CLUSTER_STRUCTURE([5,3],2)
        # topology.visualize_network(filename='img/cluster.png')
        # topology.visualize_information_flow(1,'Animation/Cluster.gif')
        # print("Test Cluster")
        # for node in topology.nodes:
        #     print(node)
        
        # Make the Random Structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_RANDOM_STRUCTURE(2)
        topology.visualize_network(filename='img/random_6.png')
        topology.visualize_information_flow(1,'Animation/Random_6.gif')
    
    # Input Parameter
    amount_of_nodes = 10
    list_with_file_names = get_split_files("diabetes_prediction_dataset.csv", amount_of_nodes, output_dir="data_for_nodes")
    large_instances = True
    if large_instances:
        # Make the fully connected Network
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_FULLY_CONNECTED_NETWORK()
        topology.visualize_network(filename='img/fully_connected_10')
        topology.visualize_information_flow(1, 'Animation/fully_connected_10.gif')
        print("test full")
        for node in topology.nodes:
            print(node)

        # Make the star structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_STAR_STRUCTURE()
        topology.visualize_network(filename='img/star_10.png')
        topology.visualize_information_flow(1,'Animation/star_6.gif')
        print("test star")
        for node in topology.nodes:
            print(node)

        # Make the ring structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_RING_STRUCTURE()
        topology.visualize_network(filename='img/ring_10.png')
        topology.visualize_information_flow(1,'Animation/ring_10.gif')
        print("test ring")
        for node in topology.nodes:
            print(node)


        # Make the cluster Structure --> not possible for small instances
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_CLUSTER_STRUCTURE([5,3],2)
        topology.visualize_network(filename='img/cluster_10.png')
        topology.visualize_information_flow(1,'Animation/Cluster_10.gif')
        print("Test Cluster")
        for node in topology.nodes:
            print(node)
        
        # Make the Random Structure
        topology = Topology(amount_of_nodes, list_with_file_names)
        topology.make_RANDOM_STRUCTURE(2)
        topology.visualize_network(filename='img/random_10.png')
        topology.visualize_information_flow(1,'Animation/Random_10.gif')