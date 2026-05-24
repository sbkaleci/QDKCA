import numpy as np
import tenpy
import tenpy.linalg.np_conserved as npc
from tenpy.networks.site import Site
from tenpy.networks.mps import MPS
from tenpy.networks.mpo import MPO
from tenpy.linalg.charges import LegCharge
import csv

def get_dkca_alpha(p1, p2, l, c, r):
    """Returns the rotation angle alpha based on control neighborhood."""
    rules = {
        (1, 1, 1): p2,
        (1, 1, 0): p1,
        (1, 0, 1): p2,
        (1, 0, 0): p1,
        (0, 1, 1): p1,
        (0, 1, 0): 0.0,
        (0, 0, 1): p1,
        (0, 0, 0): 0.0
    }
    return np.arcsin(np.sqrt(rules[(l, c, r)]))

def build_local_gate(p1, p2):
    """Builds the 6-leg tensor for the 3-site local gate G."""
    G = np.zeros((2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2), dtype=complex)
    for l in [0, 1]:
        for c in [0, 1]:
            for r in [0, 1]:
                alpha = get_dkca_alpha(p1, p2, l, c, r)
                u00, u01 = np.cos(alpha), -1j * np.sin(alpha)
                u10, u11 = -1j * np.sin(alpha), np.cos(alpha)
                for tl in [0, 1]:
                    for tr in [0, 1]:
                        # Control legs pass through; target site (center) is updated
                        G[l, tl, c, 0, r, tr,  l, tl, c, 0, r, tr] = u00
                        G[l, tl, c, 1, r, tr,  l, tl, c, 0, r, tr] = u10
                        G[l, tl, c, 0, r, tr,  l, tl, c, 1, r, tr] = u01
                        G[l, tl, c, 1, r, tr,  l, tl, c, 1, r, tr] = u11
    
    # Reshape to (pL_out, pC_out, pR_out, pL_in, pC_in, pR_in) where p = c*2 + t
    return G.reshape((4, 4, 4, 4, 4, 4))

def svd_local_gate(G):
    """Decomposes the local gate into a 3-site MPO via SVD, dropping zero singular values."""
    # Transpose to group sites: (pL_out, pL_in, pC_out, pC_in, pR_out, pR_in)
    G_mat = G.transpose((0, 3, 1, 4, 2, 5)).reshape(16, 16, 16)
    
    # SVD 1
    U1, S1, V1 = np.linalg.svd(G_mat.reshape(16, 256), full_matrices=False)
    
    # Filter out the zeroes
    keep1 = S1 > 1e-10
    U1, S1, V1 = U1[:, keep1], S1[keep1], V1[keep1, :]
    chi1 = len(S1)
    
    W0 = U1.reshape(1, 4, 4, chi1).transpose(0, 3, 1, 2)  # (wL, wR, p_out, p_in)
    
    # SVD 2
    SV1 = (S1[:, None] * V1).reshape(chi1 * 16, 16)
    U2, S2, V2 = np.linalg.svd(SV1, full_matrices=False)
    
    # Filter out the zeroes
    keep2 = S2 > 1e-10
    U2, S2, V2 = U2[:, keep2], S2[keep2], V2[keep2, :]
    chi2 = len(S2)
    
    W1 = U2.reshape(chi1, 4, 4, chi2).transpose(0, 3, 1, 2)
    W2 = (S2[:, None] * V2).reshape(chi2, 4, 4, 1).transpose(0, 3, 1, 2)
    
    return W0, W1, W2

def multiply_mpo_tensors(W_A, W_B):
    """Multiplies two MPO tensors at the same site (acts W_A * W_B on state)."""
    # Contract p_in of W_A with p_out of W_B (Added optimize=True to prevent exponential scaling on fused tensors)
    T = np.einsum('abXY, cdYZ -> acbdXZ', W_A, W_B, optimize=True)
    
    wLa, wLb, wRa, wRb, pout, pin = T.shape 
    return T.reshape(wLa * wLb, wRa * wRb, pout, pin)

def build_lambda_mpo(p1, p2, L_padded, doubled_site):
    """Constructs the global Lambda_t MPO using the correct Path 1 architecture."""
    W_gate = svd_local_gate(build_local_gate(p1, p2))
    
    def get_identity_layer():
        I_tensor = np.zeros((1, 1, 4, 4), dtype=complex)
        np.fill_diagonal(I_tensor[0, 0], 1.0)
        return [I_tensor.copy() for _ in range(L_padded)]

    # 1. Build partitioned layers
    layers = []
    for offset in [0, 1, 2]:
        layer_mpo = get_identity_layer()
        for k in range(1, L_padded - 1):
            if (k - 1) % 3 == offset:
                layer_mpo[k - 1] = multiply_mpo_tensors(layer_mpo[k - 1], W_gate[0])
                layer_mpo[k]     = multiply_mpo_tensors(layer_mpo[k], W_gate[1])
                layer_mpo[k + 1] = multiply_mpo_tensors(layer_mpo[k + 1], W_gate[2])
        layers.append(layer_mpo)

    # 2. Multiply layers to form the global G MPO
    G_global = get_identity_layer()
    for layer in layers:
        for i in range(L_padded):
            G_global[i] = multiply_mpo_tensors(layer[i], G_global[i])

    # 3. Apply the doubled-space mapping to the GLOBAL tensors
    W_npc = []
    for i in range(L_padded):
        W = G_global[i].reshape(-1, G_global[i].shape[1], 2, 2, 2, 2) # (wL, wR, c_out, t_out, c_in, t_in)
        
        # Contract input target with |0>
        GO = W[:, :, :, :, :, 0] 
        GO_conj = GO.conj()
        
        # Tensor product and contract c_out between the bra and ket copies (Optimized for speed)
        T = np.einsum('abCde, fgChi -> afbgdhei', GO, GO_conj, optimize=True)
        wLk, wLb, wRk, wRb, tok, tob, cik, cib = T.shape
        
        Lambda_tensor = T.reshape(wLk * wLb, wRk * wRb, 4, 4)
        
        # Explicitly set qconj=1 for left leg and qconj=-1 for right leg
        legL = LegCharge.from_trivial(wLk * wLb, qconj=1)
        legR = LegCharge.from_trivial(wRk * wRb, qconj=-1)
        
        # Convert to tenpy npc.Array
        T_npc = npc.Array.from_ndarray(
            Lambda_tensor, 
            [legL, legR, doubled_site.leg, doubled_site.leg.conj()], 
            labels=['wL', 'wR', 'p', 'p*']
        )
        W_npc.append(T_npc)
                
    return MPO([doubled_site] * L_padded, W_npc, bc='finite', IdL=0, IdR=0)

def run_simulation(p1=0.645, p2=0.874, chi_max=128, L=256, timesteps=200):
    """Main execution loop for the (1+1)D QCA simulation."""
    # Define doubled-space Site
    P_mat = np.diag([1., 0., 0., 1.])
    Id_mat = np.eye(4)
    site = Site(LegCharge.from_trivial(4), ['00', '01', '10', '11'], P=P_mat)
    
    Lambda_MPO = build_lambda_mpo(p1, p2, L + 2, site)
    
    # Initialize seed state (all |00> except center |11>)
    B_init = [np.zeros((4, 1, 1), dtype=complex) for _ in range(L)]
    for i in range(L):
        B_init[i][3 if i == L // 2 else 0, 0, 0] = 1.0
        
    psi = MPS.from_Bflat([site] * L, B_init, bc='finite')
    psi.canonical_form() # Ensure initial state is canonical
    psi.norm = 1.0
    
    H_vec = np.array([1., 0., 0., 1.]) # Trace vector <H|


# Create a dynamic filename based on the simulation parameters
    csv_filename = f"qdkca_sim_p1_{p1}_p2_{p2}_L_{L}_chi_{chi_max}.csv"
    print(f"Starting QDKCA Simulation | Saving data to {csv_filename}...")

    # Open the CSV file and set up the writer
    with open(csv_filename, mode='w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        # Write the header row
        csv_writer.writerow(['Time', 'S2_Entanglement', 'C2_Coherence', 'Trace'])

        for t in range(timesteps):
            # 1. Pad MPS to L+2
            B_pad = np.zeros((4, 1, 1), dtype=complex)
            B_pad[0, 0, 0] = 1.0
            Bs = [psi.get_B(i, form='B').transpose(['p', 'vL', 'vR']).to_ndarray() for i in range(psi.L)]
            Bs_padded = [B_pad] + Bs + [B_pad]
            psi_pad = MPS.from_Bflat([site] * (L + 2), Bs_padded, bc='finite')
            psi_pad.canonical_form() # Restore canonical form before application
            psi_pad.norm = psi.norm 
            
            # 2. Apply Lambda MPO & Compress
            Lambda_MPO.apply_naively(psi_pad)
            psi_pad.compress({
                'compression_method': 'SVD',
                'trunc_params': {
                    'chi_max': chi_max,
                    'svd_min': 1e-10
                }
            })
            
            # 3. Trace boundaries via <H|
            Bs_eval = [psi_pad.get_B(i, form='B').transpose(['p', 'vL', 'vR']).to_ndarray() for i in range(L + 2)]
            
            M_left = np.einsum('p, pLR -> R', H_vec, Bs_eval[0], optimize=True)
            B1_new = np.einsum('L, pLR -> p R', M_left, Bs_eval[1], optimize=True)
            Bs_eval[1] = B1_new.reshape(4, 1, B1_new.shape[1])
            
            M_right = np.einsum('p, pLR -> L', H_vec, Bs_eval[-1], optimize=True)
            B_penult_new = np.einsum('pLR, R -> pL', Bs_eval[-2], M_right, optimize=True)
            Bs_eval[-2] = B_penult_new.reshape(4, B_penult_new.shape[1], 1)
            
            # 4. Reconstruct length-L MPS
            psi = MPS.from_Bflat([site] * L, Bs_eval[1:-1], bc='finite')
            
            # FIX: Immediately restore canonical form to eliminate numerical drift
            psi.canonical_form() 
            psi.norm = psi.norm * psi_pad.norm # Inherit accumulated norm correctly
            
            # Diagnostics
            H_Bs = [H_vec.reshape(4, 1, 1) for _ in range(L)]
            H_mps = MPS.from_Bflat([site] * L, H_Bs, bc='finite')
            
            # REMOVED: H_mps.canonical_form() - Do not normalize the Trace operator!
            
            trace_val = H_mps.overlap(psi).real
            
            # Normalize trace to prevent floating point drift over long times
            if abs(trace_val) > 1e-12:
                psi.norm /= trace_val
                
            gamma = psi.overlap(psi).real
            S2 = -np.log(gamma)
            
            # Calculate classical purity by applying projector P
            psi_cl = psi.copy()
            for i in range(L):
                psi_cl.apply_local_op(i, 'P')
            
            psi_cl.canonical_form() # Restore gauge after consecutive local projections
            gamma_cl = psi_cl.overlap(psi_cl).real
            C2 = gamma - gamma_cl
            
            print(f"{t+1:<6} | {S2:<20.6f} | {C2:<20.6e} | {trace_val:.6f}")
            csv_writer.writerow([t + 1, S2, C2, trace_val])
            csvfile.flush()
        
if __name__ == "__main__":
    run_simulation(p1=0.645, p2=0.874, chi_max=32, L=128, timesteps=200)