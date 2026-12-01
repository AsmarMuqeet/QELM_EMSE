import numpy as np
import pandas as pd
import pickle
import quri_parts.circuit.gate_names as gate_names
from quri_parts.circuit.noise import ThermalRelaxationNoise, DepolarizingNoise, MeasurementNoise, BitFlipNoise, \
    NoiseModel, BitPhaseFlipNoise
from quri_parts.circuit.transpile import CliffordApproximationTranspiler
from quri_parts.core.estimator.sampling import create_sampling_concurrent_estimator
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling.shots_allocator import create_equipartition_shots_allocator

from quri_parts.qulacs.estimator import create_qulacs_density_matrix_concurrent_estimator, \
    create_qulacs_vector_concurrent_estimator
from quri_parts.core.state import quantum_state
from quri_parts.qulacs.sampler import create_qulacs_density_matrix_concurrent_sampler, create_qulacs_noisesimulator_concurrent_sampler
from quri_parts.algo.mitigation.zne import create_polynomial_extrapolate, create_zne_estimator, create_folding_random, create_folding_left
from sklearn.metrics import mean_squared_error
import copy
import warnings

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in sqrt",
    category=RuntimeWarning,
)

def get_noise_model_sherbrooke():
    callibaration = pd.read_csv("noise_model/ibm_sherbrooke_calibrations_2024-09-16T07_41_37Z.csv")
    gate_time = callibaration["Gate time (ns)"].values
    times = []
    for gt in gate_time:
        if not isinstance(gt,float):
            try:
                t1,t2 = gt.split(";")
                times.append(float(t1.split(":")[-1]))
                times.append(float(t2.split(":")[-1]))
            except Exception as e:
                times.append(float(gt.split(":")[-1]))
    gate_time = np.mean(times)

    noises = []
    read_outs = []
    indices = []
    for i in range(callibaration.shape[0]):
        qubit = callibaration.loc[i,"Qubit"]
        T1 = float(callibaration.loc[i,"T1 (us)"])
        T2 = min(float(callibaration.loc[i, "T2 (us)"]),2*T1)
        read_out = float(callibaration.loc[i,"Readout assignment error "])
        sx = float(callibaration.loc[i,"√x (sx) error "])
        x = float(callibaration.loc[i,"Pauli-X error "])
        cnot = callibaration.loc[i,"ECR error "]
        cnot_dp = []
        if not isinstance(cnot,float):
            if len(cnot.split(";"))<=1:
                cnot_qubits = int(cnot.split(":")[0].split("_")[0]),int(cnot.split(":")[0].split("_")[1])
                cnot_error = float(cnot.split(":")[1])
                cnot_dp.append(DepolarizingNoise(error_prob=cnot_error, qubit_indices=cnot_qubits, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits, target_gates=[gate_names.CNOT]))
            else:
                semi_split = cnot.split(";")
                cnot_qubits1 = int(semi_split[0].split(":")[0].split("_")[0]), int(semi_split[0].split(":")[0].split("_")[1])
                cnot_error1 = float(semi_split[0].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error1, qubit_indices=cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_qubits2 = int(semi_split[1].split(":")[0].split("_")[0]), int(semi_split[1].split(":")[0].split("_")[1])
                cnot_error2 = float(semi_split[1].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error2, qubit_indices=cnot_qubits2, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits2, target_gates=[gate_names.CNOT]))

        dp1 = DepolarizingNoise(error_prob=sx,qubit_indices=[qubit],target_gates=[gate_names.Sdag])
        noises.append(dp1)
        therm1 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.Sdag])
        noises.append(therm1)
        dp2 = DepolarizingNoise(error_prob=x,qubit_indices=[qubit],target_gates=[gate_names.X])
        noises.append(dp2)
        therm2 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.X])
        noises.append(therm2)
        if len(cnot_dp)>0:
            for dp3 in cnot_dp:
                noises.append(dp3)

        indices.append(qubit)
        read_outs.append(BitFlipNoise(read_out))

    meas = MeasurementNoise(read_outs,indices)
    noises.append(meas)
    noise_model = NoiseModel(noises)
    return noise_model

def get_noise_model_torino():
    callibaration = pd.read_csv("noise_model/ibm_torino_calibrations_2024-09-17T08_40_54Z.csv")
    gate_time = callibaration["Gate time (ns)"].values
    times = []
    for gt in gate_time:
        if not isinstance(gt,float):
            try:
                t1,t2 = gt.split(";")
                times.append(float(t1.split(":")[-1]))
                times.append(float(t2.split(":")[-1]))
            except Exception as e:
                times.append(float(gt.split(":")[-1]))
    gate_time = np.mean(times)

    noises = []
    read_outs = []
    indices = []
    for i in range(callibaration.shape[0]):
        qubit = callibaration.loc[i,"Qubit"]
        T1 = float(callibaration.loc[i,"T1 (us)"])
        T2 = min(float(callibaration.loc[i, "T2 (us)"]),2*T1)
        read_out = float(callibaration.loc[i,"Readout assignment error "])
        sx = float(callibaration.loc[i,"√x (sx) error "])
        x = float(callibaration.loc[i,"Pauli-X error "])
        cnot = callibaration.loc[i,"CZ error "]
        cnot_dp = []
        if not isinstance(cnot,float):
            if len(cnot.split(";"))<=1:
                cnot_qubits = int(cnot.split(":")[0].split("_")[0]),int(cnot.split(":")[0].split("_")[1])
                cnot_error = float(cnot.split(":")[1])
                cnot_dp.append(DepolarizingNoise(error_prob=cnot_error, qubit_indices=cnot_qubits, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits, target_gates=[gate_names.CNOT]))
            else:
                semi_split = cnot.split(";")
                cnot_qubits1 = int(semi_split[0].split(":")[0].split("_")[0]), int(semi_split[0].split(":")[0].split("_")[1])
                cnot_error1 = float(semi_split[0].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error1, qubit_indices=cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_qubits2 = int(semi_split[1].split(":")[0].split("_")[0]), int(semi_split[1].split(":")[0].split("_")[1])
                cnot_error2 = float(semi_split[1].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error2, qubit_indices=cnot_qubits2, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits2, target_gates=[gate_names.CNOT]))

        dp1 = DepolarizingNoise(error_prob=sx,qubit_indices=[qubit],target_gates=[gate_names.Sdag])
        noises.append(dp1)
        therm1 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.Sdag])
        noises.append(therm1)
        dp2 = DepolarizingNoise(error_prob=x,qubit_indices=[qubit],target_gates=[gate_names.X])
        noises.append(dp2)
        therm2 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.X])
        noises.append(therm2)
        if len(cnot_dp)>0:
            for dp3 in cnot_dp:
                noises.append(dp3)

        indices.append(qubit)
        read_outs.append(BitFlipNoise(read_out))

    meas = MeasurementNoise(read_outs,indices)
    noises.append(meas)
    noise_model = NoiseModel(noises)
    return noise_model

def get_noise_model_fez():
    callibaration = pd.read_csv("noise_model/ibm_fez_calibrations_2024-09-17T10_14_13Z.csv")
    gate_time = callibaration["Gate time (ns)"].values
    times = []
    for gt in gate_time:
        if not isinstance(gt,float):
            try:
                t1,t2 = gt.split(";")
                times.append(float(t1.split(":")[-1]))
                times.append(float(t2.split(":")[-1]))
            except Exception as e:
                times.append(float(gt.split(":")[-1]))
    gate_time = np.mean(times)

    noises = []
    read_outs = []
    indices = []
    for i in range(callibaration.shape[0]):
        qubit = callibaration.loc[i,"Qubit"]
        T1 = float(callibaration.loc[i,"T1 (us)"])
        T2 = min(float(callibaration.loc[i, "T2 (us)"]),2*T1)
        read_out = float(callibaration.loc[i,"Readout assignment error "])
        sx = float(callibaration.loc[i,"√x (sx) error "])
        x = float(callibaration.loc[i,"Pauli-X error "])
        cnot = callibaration.loc[i,"CZ error "]
        cnot_dp = []
        if not isinstance(cnot,float):
            if len(cnot.split(";"))<=1:
                cnot_qubits = int(cnot.split(":")[0].split("_")[0]),int(cnot.split(":")[0].split("_")[1])
                cnot_error = float(cnot.split(":")[1])
                cnot_dp.append(DepolarizingNoise(error_prob=cnot_error, qubit_indices=cnot_qubits, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits, target_gates=[gate_names.CNOT]))
            else:
                semi_split = cnot.split(";")
                cnot_qubits1 = int(semi_split[0].split(":")[0].split("_")[0]), int(semi_split[0].split(":")[0].split("_")[1])
                cnot_error1 = float(semi_split[0].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error1, qubit_indices=cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits1, target_gates=[gate_names.CNOT]))
                cnot_qubits2 = int(semi_split[1].split(":")[0].split("_")[0]), int(semi_split[1].split(":")[0].split("_")[1])
                cnot_error2 = float(semi_split[1].split(":")[1])
                cnot_dp.append(
                    DepolarizingNoise(error_prob=cnot_error2, qubit_indices=cnot_qubits2, target_gates=[gate_names.CNOT]))
                cnot_dp.append(ThermalRelaxationNoise(T1, T2, gate_time, 0, cnot_qubits2, target_gates=[gate_names.CNOT]))

        dp1 = DepolarizingNoise(error_prob=sx,qubit_indices=[qubit],target_gates=[gate_names.Sdag])
        noises.append(dp1)
        therm1 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.Sdag])
        noises.append(therm1)
        dp2 = DepolarizingNoise(error_prob=x,qubit_indices=[qubit],target_gates=[gate_names.X])
        noises.append(dp2)
        therm2 = ThermalRelaxationNoise(T1,T2,gate_time,0,[qubit],target_gates=[gate_names.X])
        noises.append(therm2)
        if len(cnot_dp)>0:
            for dp3 in cnot_dp:
                noises.append(dp3)

        indices.append(qubit)
        read_outs.append(BitFlipNoise(read_out))

    meas = MeasurementNoise(read_outs,indices)
    noises.append(meas)
    noise_model = NoiseModel(noises)
    return noise_model


def get_mean_noise_model():
    callibaration = pd.read_csv("noise_model/ibm_sherbrooke_calibrations_2024-09-16T07_41_37Z.csv")
    gate_time = callibaration["Gate time (ns)"].values
    times = []
    for gt in gate_time:
        if not isinstance(gt,float):
            try:
                t1,t2 = gt.split(";")
                times.append(float(t1.split(":")[-1]))
                times.append(float(t2.split(":")[-1]))
            except Exception as e:
                times.append(float(gt.split(":")[-1]))
    gate_time = np.mean(times)

    avg_T1 = []
    avg_T2 = []
    read_outs = []
    cnot_error = []
    for i in range(callibaration.shape[0]):
        qubit = callibaration.loc[i,"Qubit"]
        T1 = float(callibaration.loc[i,"T1 (us)"])
        T2 = min(float(callibaration.loc[i, "T2 (us)"]),2*T1)
        read_out = float(callibaration.loc[i,"Readout assignment error "])
        read_outs.append(read_out)
        avg_T1.append(T1)
        avg_T2.append(T2)
        cnot = callibaration.loc[i,"ECR error "]
        if not isinstance(cnot,float):
            if len(cnot.split(";"))<=1:
                cnot_error.append(float(cnot.split(":")[1]))
            else:
                semi_split = cnot.split(";")
                cnot_error1 = float(semi_split[0].split(":")[1])
                cnot_error2 = float(semi_split[1].split(":")[1])
                cnot_error.append(cnot_error1)
                cnot_error.append(cnot_error2)

    Dp1 = DepolarizingNoise(0.001,[],[gate_names.X,gate_names.Sdag])
    Dp2 = DepolarizingNoise(np.mean(cnot_error),[],[gate_names.CNOT])
    therm = ThermalRelaxationNoise(np.mean(avg_T1),np.mean(avg_T2),gate_time,0,[],target_gates=[gate_names.X,gate_names.Sdag,gate_names.CNOT])
    meas = MeasurementNoise([BitPhaseFlipNoise(np.mean(read_outs))])
    noise_model = NoiseModel([Dp1,Dp2,meas])
    return noise_model


def execute(input_vect,reservoir,observables,noise_model):
    circuit = reservoir.compile(input_vect)
    state = quantum_state(reservoir.total_size, circuit=circuit)
    estimator = create_qulacs_density_matrix_concurrent_estimator(noise_model)
    if len(observables)>1:
        estimate = estimator(observables, [state])
    else:
        estimate = estimator([observables], [state])

    return np.array([est.value.real for est in estimate])


def execute_sampling(input_vect,reservoir,observables,noise_model):
    if noise_model=="sherbrooke":
        noise_model = get_noise_model_sherbrooke()
    elif noise_model=="torino":
        noise_model = get_noise_model_torino()
    elif noise_model=="fez":
        noise_model = get_noise_model_fez()
    elif noise_model==None:
        noise_model = NoiseModel()

    circuit = reservoir.compile(input_vect)
    state = quantum_state(reservoir.total_size, circuit=circuit)
    estimator = create_sampling_concurrent_estimator(1024,create_qulacs_noisesimulator_concurrent_sampler(noise_model,concurrency=24),bitwise_commuting_pauli_measurement,create_equipartition_shots_allocator())
    #estimator = create_qulacs_density_matrix_concurrent_estimator(noise_model)
    if len(observables)>1:
        estimate = estimator(observables, [state])
    else:
        estimate = estimator([observables], [state])

    return np.array([est.value.real for est in estimate])



def execute_process(input_vect,reservoir,observables,noise_model):
    if noise_model==None:
        noise_model = NoiseModel()

    elif noise_model=="sherbrooke":
        noise_model = get_noise_model_sherbrooke()
    elif noise_model=="torino":
        noise_model = get_noise_model_torino()
    elif noise_model=="fez":
        noise_model = get_noise_model_fez()
        
    circuit = reservoir.compile(input_vect)
    state = quantum_state(reservoir.total_size, circuit=circuit)
    #executor = ProcessPoolExecutor(max_workers=10)
    estimator = create_qulacs_density_matrix_concurrent_estimator(noise_model,concurrency=24)
    if len(observables)>1:
        estimate = estimator(observables, [state])
    else:
        estimate = estimator([observables], [state])

    return np.array([est.value.real for est in estimate])



def execute_circuit_observable(circuit,observables,noise_model):
    state = quantum_state(circuit.qubit_count, circuit=circuit)
    estimator = create_qulacs_density_matrix_concurrent_estimator(noise_model,concurrency=24)
    if len(observables)>1:
        estimate = estimator(observables, [state])
    else:
        estimate = estimator([observables], [state])

    return np.array([est.value.real for est in estimate])

def execute_zne(input_vect,reservoir,observables,noise_model):
    circuit = reservoir.compile(input_vect)
    state = quantum_state(reservoir.total_size, circuit=circuit)

    folding = create_folding_random()
    scale_factors = [1.0, 2.0, 3.0]
    poly_extrapolation = create_polynomial_extrapolate(order=2)
    estimator = create_zne_estimator(
        create_qulacs_density_matrix_concurrent_estimator(noise_model,concurrency=24), scale_factors, poly_extrapolation, folding
    )
    data = []
    for obs in observables:
        estimate = estimator(obs, state)
        data.append(estimate.value.real)

    return np.array(data)

def execute_zne_poly(input_vect,reservoir,observables,noise_model):

    if isinstance(noise_model,str):
        if noise_model=="sherbrooke":
            noise_model = get_noise_model_sherbrooke()
        elif noise_model=="torino":
            noise_model = get_noise_model_torino()
        elif noise_model=="fez":
            noise_model = get_noise_model_fez()
    else:
        pass

    circuit = reservoir.compile(input_vect)
    state = quantum_state(reservoir.total_size, circuit=circuit)

    folding = create_folding_left()
    scale_factors = [1.0, 2.0, 3.0, 5.0]
    poly_extrapolation = create_polynomial_extrapolate(order=3)
    estimator = create_zne_estimator(
        create_qulacs_density_matrix_concurrent_estimator(noise_model,concurrency=24), scale_factors, poly_extrapolation, folding
    )
    data = []
    for obs in observables:
        estimate = estimator(obs, state)
        data.append(estimate.value.real)

    return np.array(data)

def execute_circuit(circuit,observable,noise_model):
    state = quantum_state(circuit.qubit_count, circuit=circuit)
    estimator = create_qulacs_density_matrix_concurrent_estimator(noise_model)
    if isinstance(observable,list):
        estimate = estimator(observable, [state])
        return np.array([est.value.real for est in estimate])
    else:
        estimate = estimator([observable], [state])
        return np.array([est.value.real for est in estimate])

def get_static_features(circuit):
    g1 = 0
    g2 = 0
    for g in circuit.gates:
        if g.name=='CNOT':
            g2+=1
        else:
            g1+=1

    width = circuit.qubit_count
    depth = circuit.depth
    return {"width":width,"depth":depth,"1q":g1,"2q":g2}

def add_dynamic_features(features, circuit):
    noise_model = get_noise_model_sherbrooke()
    clifford_approximation = CliffordApproximationTranspiler()
    circ = clifford_approximation(circuit)
    qubits = circuit.qubit_count

    observables = []
    for i in range(qubits):
        observables.append(pauli_label(f"Z{i}"))
    Z = execute_circuit_observable(circ,observables,noise_model)
    idZ = execute_circuit_observable(circ,observables,NoiseModel())
    Z = mean_squared_error(idZ,Z)

    observables = []
    for i in range(qubits):
        observables.append(pauli_label(f"X{i}"))

    X = execute_circuit_observable(circ, observables, noise_model)
    idX = execute_circuit_observable(circ, observables, NoiseModel())
    X = mean_squared_error(idX, X)

    observables = []
    for i in range(qubits):
        observables.append(pauli_label(f"Y{i}"))

    Y = execute_circuit_observable(circ, observables, noise_model)
    idY = execute_circuit_observable(circ, observables, NoiseModel())
    Y = mean_squared_error(idY, Y)

    features["Z"] = Z
    features["X"] = X
    features["Y"] = Y
    return features

def execute_qlear(input_vect,reservoir,observables,noise_model):

    with open("qlear_model_lgb","rb") as openfile:
        qlear_model = pickle.load(openfile)

    if isinstance(noise_model,str):
        if noise_model=="sherbrooke":
            noise_model = get_noise_model_sherbrooke()
        elif noise_model=="torino":
            noise_model = get_noise_model_torino()
        elif noise_model=="fez":
            noise_model = get_noise_model_fez()
    else:
        pass
    
    circuit = reservoir.compile(input_vect)
    features = get_static_features(circuit)
    features = add_dynamic_features(features,circuit)
    df = pd.DataFrame(columns=['width', 'depth','1q','2q','Z',"X","Y","O"])

    result = execute_circuit(circuit,observables,noise_model)
    for res in result:
        f = copy.deepcopy(features)
        f["O"] = res
        df.loc[len(df)] = f

    return qlear_model.predict(df).reshape(-1)

if __name__ == '__main__':
    get_mean_noise_model()