import random
from nodes_datastructure import Node

class Topology:
    def __init__(self, amount_of_nodes, list_with_file_names):
        self.amount_of_nodes = amount_of_nodes
        self.list_with_file_names = list_with_file_names
        self.nodes = self.gen_nodes()

    def gen_nodes(self):
        list_with_nodes = []
        for i in range(0, self.amount_of_nodes):
            node = Node(i, self.list_with_file_names[i])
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

