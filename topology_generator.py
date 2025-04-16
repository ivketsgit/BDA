import random
from nodes_datastructure import Node


class Topology:
    def __init__(self, amount_of_nodes, list_with_file_names,nodes=False,shape='o'):
        self.amount_of_nodes = amount_of_nodes
        self.list_with_file_names = list_with_file_names
        if nodes == False:
            self.nodes = self.gen_nodes(shape)
        else:
            self.nodes = nodes

    def gen_nodes(self, shape):
        list_with_nodes = []
        for i in range(0, self.amount_of_nodes):
            node = Node(i, self.list_with_file_names[i], shape)
            list_with_nodes.append(node)
        return list_with_nodes
    
    def make_FULLY_CONNECTED_NETWORK(self):
        for node in self.nodes:
            for node_neighbor in self.nodes:
                if node != node_neighbor:
                    node.add_Neighbor(node_neighbor)

    def make_STAR_STRUCTURE(self, chosen_id = None):
        if chosen_id == None:
            star_node_index = random.randint(1, self.amount_of_nodes)  
        else:
            star_node_index = chosen_id
        star_node = self.nodes[star_node_index - 1]
        for node_neighbor in self.nodes:
            star_node.add_Neighbor(node_neighbor)

    def make_RING_STRUCTURE(self):
        for index, node in enumerate(self.nodes):
            node.add_Neighbor(self.nodes[(index - 1) % self.amount_of_nodes])
            node.add_Neighbor(self.nodes[(index + 1) % self.amount_of_nodes])

    def make_RANDOM_STRUCTURE(self, min_number_neighbors):
        for node in self.nodes:
            amount_of_neighbors = random.randint(min_number_neighbors, self.amount_of_nodes) - len(node.neighbors)
            neighbor_ids = generate_list(amount_of_neighbors, self.amount_of_nodes - 1, node.id)
            
            for neighbor_id in neighbor_ids:
                node.add_Neighbor(self.nodes[neighbor_id])
    
    def make_CLUSTER_STRUCTURE(self, sizes_clusters, min_number_neighbors):
        if sum(sizes_clusters) > len(self.nodes):
            raise ValueError("Not enough elements in the list to create subsets of the given sizes.")

        node_groups = ['o','s','^','D','v','<','>','h']

        print(self.nodes)
        subsets = []
        start = 0
        for shape_index, size in enumerate(sizes_clusters):
            subset_nodes = self.nodes[start:start+size]
            subset_file_names = self.nodes[start:start+size]
            topology = Topology(size, subset_file_names, subset_nodes, node_groups[shape_index])
            topology.make_FULLY_CONNECTED_NETWORK()
            if len(subset_nodes) < size:
                raise ValueError("Not enough elements to complete the subset.")
            subsets.append(subset_nodes)
            start += size
            
        subset_random_nodes = self.nodes[start:self.amount_of_nodes]
        subset_random_file_names = self.nodes[start:self.amount_of_nodes]
        topology = Topology(self.amount_of_nodes - start, subset_random_file_names, subset_random_nodes, node_groups[len(sizes_clusters)])
        topology.make_RANDOM_STRUCTURE(min_number_neighbors)

        #connect cluster with random nodes of the 
        for subset in subsets:
            num_to_select = random.randint(1, len(subset))  # at least one
            selected = random.sample(subset, num_to_select)
            for node in selected:
                num_to_select = random.randint(1, len(subset_random_nodes))
                selected_random_part = random.sample(subset_random_nodes, num_to_select)
                for node_neighbor in selected_random_part:
                    node.add_Neighbor(node_neighbor)
        
        print(self.nodes)



        
    
    def train_mls_warmup(self):
        for node in self.nodes:
            node.train_ml_warmup()
    
    
    def train_mls(self):
        for node in self.nodes:
            node.train_ml()

    def update_parameters(self):
        for node in self.nodes:
            node.updated_own_parameters()

def generate_list(n, x, y):
    result = []
    while len(result) < n:
        num = random.randint(0, x)
        if num != y:
            result.append(num)
    return result

