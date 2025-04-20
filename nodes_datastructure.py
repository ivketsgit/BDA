import random
import numpy as np
import pandas as pd
from ml_model import train_model, train_model_warmup, preprocessor_data

class Node:
    def __init__(self, id, datafile, shape, gossip_probability=None):
        self.id = id
        self.neighbors = []
        self.data = pd.read_csv(datafile)
        self.X_train,self.X_test,self.y_train,self.y_test = preprocessor_data(pd.read_csv(datafile))
        self.gossip_probability = gossip_probability # float 0 <= <= 1.0
        self.gathered_parameters = {}
        self.shape = shape
        self.score = 0
    
    def __repr__(self):
        neighbor_ids = [neighbor.id for neighbor in self.neighbors]
        return f"Node({self.id} with neighbors {neighbor_ids})"
    
    def send_parameters(self, data):
        for neighbor in self.neighbors:
            neighbor.receive_data(data, self.id)

    def send_parameters_gossip(self, data):
        if self.gossip_probability == None:
            print("sending to all neighbors")
            self.send_parameters(data)
            return
        
        for neighbor in self.neighbors:
            random_number = random.uniform()
            if random_number <= self.gossip_probability:
                neighbor.receive_data(data, self.id)

    def receive_data(self, data, sender_id):
        # print(f"Node {self.id} received data from {sender_id}")
        self.gathered_parameters[sender_id] = data

    def add_Neighbor(self, neighbor):
        if neighbor != self and neighbor not in self.neighbors:
            self.neighbors.append(neighbor)
            neighbor.add_Neighbor(self)
            self.gathered_parameters[neighbor.id] = []

    def train_ml_warmup(self):
        print(f"Training Warmup in node {self.id}")
        parameters, score = train_model_warmup(self.X_train,self.X_test,self.y_train,self.y_test,max_iter=1)
        self.score = score
        self.gathered_parameters[self.id] = parameters
        # Gathered Parameters are being stored correctly
        self.send_parameters(parameters)

    def train_ml(self):
        print(f"Training in node {self.id}")
        own_parameter = self.gathered_parameters[self.id]
        old_weights,old_bias = own_parameter
        print(f"Node : {self.id}")
        # print(f"\n Weights before training: {old_weights}")
        parameters, score = train_model(self.X_train,self.X_test,self.y_train,self.y_test,own_parameter,max_iter=1)
        self.score = score
        new_weights,new_bias = parameters
        
        # print(f"\n Weights after training: {new_weights}")
            
        self.gathered_parameters[self.id] = parameters
        self.send_parameters(parameters)

    def updated_own_parameters(self):
        sources = list(self.gathered_parameters.keys())
        num_sources = len(self.neighbors) + 1

        all_weights = [self.gathered_parameters[src][0] for src in sources]  
        all_biases = [self.gathered_parameters[src][1] for src in sources]  

        num_layers = len(all_weights[0])

        # for layer in range(num_layers):
        #     weights_list = [all_weights[i][layer] for i in range(num_sources)]
        #     print(f"Layer {layer} weights shapes: {[w.shape for w in weights_list]}")

        avg_weights = [np.mean([all_weights[i][layer] for i in range(num_sources)], axis=0) for layer in range(num_layers)]
        avg_biases = [np.mean([all_biases[i][layer] for i in range(num_sources)], axis=0) for layer in range(num_layers)]

        # print(f"weights after Averaging with new data:\n {avg_weights}")
        self.gathered_parameters[self.id] = [avg_weights, avg_biases]