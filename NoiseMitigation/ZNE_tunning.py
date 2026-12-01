import pickle

import mitiq.zne.inference
import numpy as np
from mitiq.benchmarks import generate_rb_circuits
from mitiq.zne import execute_with_zne
from mitiq.zne.scaling import (
    fold_gates_at_random,
    fold_global,
    fold_all
)
from mitiq.zne.inference import LinearFactory, RichardsonFactory, PolyFactory
from mitiq import (
    Calibrator,
    Settings,
    execute_with_mitigation,
    MeasurementResult,
)
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke, FakeTorino

n_qubits = 2
depth_circuit = 50
shots = 4000

fakebackend = FakeTorino()


circuit = generate_rb_circuits(n_qubits, depth_circuit,return_type="qiskit")[0]
circuit.measure_all()
print(len(circuit))

def execute_calibration(qiskit_circuit):
    """Execute the input circuits and return the measurement results."""
    noisy_backend = fakebackend
    noisy_result = noisy_backend.run(qiskit_circuit, shots=shots).result()
    noisy_counts = noisy_result.get_counts(qiskit_circuit)
    noisy_counts = { k.replace(" ",""):v for k, v in noisy_counts.items()}
    measurements = MeasurementResult.from_counts(noisy_counts)
    return measurements

RBSettings = Settings(
    benchmarks=[
        {
            "circuit_type": "rb",
            "num_qubits": 2,
            "circuit_depth": 50,
        },
    ],
    strategies=[
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": RichardsonFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": RichardsonFactory([1.0, 3.0, 5.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": LinearFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": LinearFactory([1.0, 3.0, 5.0]),
        },

        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": RichardsonFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": RichardsonFactory([1.0, 3.0, 5.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": LinearFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": LinearFactory([1.0, 3.0, 5.0]),
        },

        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": RichardsonFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": RichardsonFactory([1.0, 3.0, 5.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": LinearFactory([1.0, 2.0, 3.0]),
        },
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": LinearFactory([1.0, 3.0, 5.0]),
        },
        # Poly
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": PolyFactory([1.0, 2.0, 3.0],2),
        },
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": PolyFactory([1.0, 3.0, 5.0], 2),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": PolyFactory([1.0, 2.0, 3.0], 2),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": PolyFactory([1.0, 3.0, 5.0], 2),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": PolyFactory([1.0, 2.0, 3.0], 2),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": PolyFactory([1.0, 3.0, 5.0], 2),
        },
        #Poly 3
        {
            "technique": "zne",
            "scale_noise": fold_all,
            "factory": PolyFactory([1.0, 2.0, 3.0, 5.0], 3),
        },
        {
            "technique": "zne",
            "scale_noise": fold_global,
            "factory": PolyFactory([1.0, 2.0, 3.0, 5.0], 3),
        },
        {
            "technique": "zne",
            "scale_noise": fold_gates_at_random,
            "factory": PolyFactory([1.0, 2.0, 3.0, 5.0], 3),
        },

    ],
)

cal = Calibrator(execute_calibration, frontend="qiskit", settings=RBSettings)
cal.run(log="flat")

# sherbrooke = poly 3, scale 1.0,2.0,3.0,5.0, fold global
# Torino =