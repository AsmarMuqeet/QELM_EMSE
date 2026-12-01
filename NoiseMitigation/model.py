from qiskit import QuantumCircuit
import numpy as np
from qiskit import transpile
from quri_parts.qiskit.circuit import circuit_from_qiskit


class HEEIsingReservoir:
    def __init__(self,feature_num,depth=1):
        self.feature_num = feature_num
        self.qubit_num = feature_num
        self.qubits_per_feature = 1
        self.total_size = self.qubit_num
        self.depth = depth
        self.reservoir = self.get_reservoir()

    def get_encoder(self,input_vect):

        if len(input_vect) != self.feature_num:
            raise ValueError("Input size is not correct")

        circuit = QuantumCircuit(self.qubit_num)

        for _ in range(self.depth):
            for i in range(self.feature_num):
                # In the case there are multiple encoding qubits per feature
                for j in range(self.qubits_per_feature):
                    qubit_acted_on = i * self.qubits_per_feature + j
                    circuit.rx(input_vect[i],qubit_acted_on)

            for i in range(self.qubit_num - 1):
                circuit.cz(i, i + 1)
            if self.qubit_num > 1:
                circuit.cz(self.qubit_num - 1, 0)
        return circuit

    def get_reservoir(self):
        qc = QuantumCircuit(self.total_size)
        for i in range(self.total_size):  # i runs 0 to nqubit-1
            Jx = -1.0 + 2.0 * np.random.rand()  # random number in -1~1
            qc.rx(Jx, i)
            for j in range(i + 1, self.total_size):
                J_ij = -1.0 + 2.0 * np.random.rand()
                qc.rzz(J_ij, i, j)
        return qc.copy()

    def compile(self,input_vect):
        circuit = self.get_encoder(input_vect)
        circuit = circuit.compose(self.reservoir)
        circuit = transpile(circuit,basis_gates=['cx','id','rz','sx','x'])
        circuit = circuit_from_qiskit(circuit)
        return circuit

class HEERotationReservoir:
    def __init__(self,feature_num,depth=1):
        self.feature_num = feature_num
        self.qubit_num = feature_num
        self.qubits_per_feature = 1
        self.total_size = self.qubit_num
        self.depth = depth
        self.reservoir = self.get_reservoir()

    def get_encoder(self,input_vect):

        if len(input_vect) != self.feature_num:
            raise ValueError("Input size is not correct")

        circuit = QuantumCircuit(self.qubit_num)

        for _ in range(self.depth):
            for i in range(self.feature_num):
                # In the case there are multiple encoding qubits per feature
                for j in range(self.qubits_per_feature):
                    qubit_acted_on = i * self.qubits_per_feature + j
                    circuit.rx(input_vect[i],qubit_acted_on)

            for i in range(self.qubit_num - 1):
                circuit.cz(i, i + 1)
            if self.qubit_num > 1:
                circuit.cz(self.qubit_num - 1, 0)
        return circuit

    def get_reservoir(self):
        circuit = QuantumCircuit(self.total_size)
        for _ in range(self.depth):
            for i in range(self.total_size):
                choice = np.random.choice([0, 1, 2])
                if choice == 0:
                    circuit.rx(np.random.rand() * 2 * np.pi, i)
                elif choice == 1:
                    circuit.ry(np.random.rand() * 2 * np.pi, i)
                elif choice == 2:
                    circuit.rz(np.random.rand() * 2 * np.pi, i)
            for i in range(self.total_size - 1):
                circuit.cz(i, i + 1)
            if self.total_size > 1:
                circuit.cz(self.total_size - 1, 0)
        return circuit.copy()

    def compile(self,input_vect):
        circuit = self.get_encoder(input_vect)
        circuit = circuit.compose(self.reservoir)
        circuit = transpile(circuit,basis_gates=['cx','id','rz','sx','x'])
        circuit = circuit_from_qiskit(circuit)
        return circuit


