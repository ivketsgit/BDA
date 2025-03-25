class Node:
    def __init__(self, id, datafile):
        self.id = id
        self.neighbors = []
        self.data = datafile
    
    def __repr__(self):
        neighbor_ids = [neighbor.id for neighbor in self.neighbors]
        return f"Node({self.id} with neighbors {neighbor_ids})"
    
    def send_parameters(self, data):
        for neighbor in self.neighbors:
            neighbor.receive_data(data)

    def receive_data(self, data):
        print(f"Node {self.id} received data: {data}")

    def add_Neighbor(self, neighbor):
        if neighbor != self and neighbor not in self.neighbors:
            self.neighbors.append(neighbor)
            neighbor.add_Neighbor(self)