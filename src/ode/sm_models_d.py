from re import X
import numpy as np
from scipy.integrate import solve_ivp
from src.functions import set_time
import torch
import os
from omegaconf import OmegaConf

class SynchronousMachineModels():
    def __init__(self, config):
        """
        Initialize the synchronous machine model with the given configuration.

        Parameters:
            config (dict): The configuration of the model.
            
        Attributes:
            params_dir (str): The path to the parameters directory.
            machine_num (int): The number of the machine to be used.
            model_flag (str): The model to be used.
            define the parameters of the machine based on the machine_num
            define the parameters of the power system
        """

        self.params_dir = config.dirs.params_dir # path to the parameters directory
        self.machine_num = config.model.machine_num # the number of the machine to be used
        self.model_flag = config.model.model_flag # the model to be used
        self.define_machine_params() # define the parameters of the machine based on the machine_num
        self.define_system_params() # define the parameters of the power system
        
        
    def define_machine_params(self):
        """
        Define the parameters of the synchronous machine based on the machine_num
        and potentially the parameters of the AVR and the Governor.

        Returns:
            Attributes: The parameters of the synchronous machine the AVR and the Governor
        """
        machine_params_path = os.path.join(self.params_dir, "machine" + str(self.machine_num) + ".yaml") # path to the selected machine parameters
        machine_params = OmegaConf.load(machine_params_path)

        if self.model_flag == "sauerpai1":
            for param in ["D", "H", "P_m", "Ra", "Xl", "Xd", "X_d", "X__d", "Xq", "X_q", "X__q", "T_d0", "T__d0", "T_q0", "T__q0", "KA"]:
                setattr(self, param, getattr(machine_params, param))
            return

        if self.model_flag=="SM6_IB_AVR_bruno":
            for param in ["D", "H", "P_m", "Ra", "Xl", "Xd", "X_d", "X__d", 
                          "Xq", "X_q", "X__q", "T_d0", "T__d0", "T_q0", "T__q0", 
                          "Kexc_simple", "Xline", "Rline", "S_base_sys", "S_base_mach", "Vref"]: #  "K_p", "K_i", "T_E"
                setattr(self, param, getattr(machine_params, param))
            # Convert line and power parameters from network base to machine base
            if hasattr(self, 'Rline'):
                self.Rline_mach = self.Rline# * (self.S_base_sys/self.S_base_mach)
                self.Xline_mach = self.Xline# * (self.S_base_sys/self.S_base_mach)
            if hasattr(self, 'P_m'):
                self.P_m_mach = self.P_m*(self.S_base_sys/self.S_base_mach)
            return

        if self.model_flag == "SM_two_axis_bruno":
            for param in ["D", "H", "P_m", "Ra", "Xd", "X_d", "Xq", 
                          "X_q", "T_d0", "T_q0", "Kexc_simple","Xline", 
                          "Rline", "S_base_sys", "S_base_mach", "Vref"]:
                setattr(self, param, getattr(machine_params, param))
            # Convert line and power parameters from network base to machine base
            if hasattr(self, 'Rline'):
                self.Rline_mach = self.Rline# * (self.S_base_sys/self.S_base_mach)
                self.Xline_mach = self.Xline# * (self.S_base_sys/self.S_base_mach)
            if hasattr(self, 'P_m'):
                self.P_m_mach = self.P_m*(self.S_base_sys/self.S_base_mach)
            return

        if not(self.model_flag=="SM_IB"):
            for param in ['X_d_dash', 'X_q_dash', 'H', 'D', 'T_d_dash', 'X_d', 'T_q_dash', 'X_q', 'E_fd', 'P_m']:
                setattr(self, param, getattr(machine_params, param))
        else:
            for param in ['H', 'D', 'X_d_dash', 'X_q_dash', 'P_m']:
                setattr(self, param, getattr(machine_params, param))

        if self.model_flag=="SM6":
            self.model_name = "6th order Synchronous Machine Model"
            for param in ['T_d_dash_dash', 'T_q_dash_dash', 'X_d_dash_dash', 'X_q_dash_dash']:
                setattr(self, param, getattr(machine_params, param))

        if self.model_flag=="SM_AVR" or self.model_flag=="SM_AVR_GOV": 
            avr_params_path= os.path.join(self.params_dir,"avr.yaml") #path to the automatic voltage regulator parameters
            avr_params= OmegaConf.load(avr_params_path)
            for param in ['K_A', 'T_A', 'K_E', 'T_E', 'K_F', 'T_F', 'V_ref']:
                setattr(self, param, getattr(avr_params, param))


        else: 
            avr_params=None

        if self.model_flag=="SM_AVR_GOV":
            gov_params_path= os.path.join(self.params_dir,"gov.yaml") #path to the governor parameters
            gov_params= OmegaConf.load(gov_params_path)
            for param in ['P_c', 'R_d', 'T_ch', 'T_sv']:
                setattr(self, param, getattr(gov_params, param))
        else:
            gov_params=None
                
        return 
    
    def define_system_params(self):
        """
        Define the parameters of the power system.

        Returns:
            dict: The parameters of the power system.
        """
        system_params_path = os.path.join(self.params_dir, "system_bus.yaml")
        system_params = OmegaConf.load(system_params_path)
        for param in ['Vs', 'theta_vs', 'omega_B']:
            setattr(self, param, getattr(system_params, param))
        return 


    def calculate_voltages(self, theta, I_d, I_q):
        """
        Calculate the voltage V_t based on the given inputs, for AVR model

        Parameters:
        theta (rad): The angle in radians.
        I_d (pu): The d-axis current.
        I_q (pu): The q-axis current.

        Returns:
        float: The magnitude of the total voltage V_t(pu).
        """
        Re = 0.0
        Xep = 0.1
        if isinstance(theta, torch.Tensor):
            V_d = Re * I_d - Xep * I_q + self.Vs * torch.sin(theta - self.theta_vs)
            V_q = Re * I_q + Xep * I_d + self.Vs * torch.cos(theta - self.theta_vs)
            V_t = torch.sqrt(V_d ** 2 + V_q ** 2)
        else:
            V_d = Re * I_d - Xep * I_q + self.Vs * np.sin(theta - self.theta_vs)
            V_q = Re * I_q + Xep * I_d + self.Vs * np.cos(theta - self.theta_vs)
            V_t = np.sqrt(V_d ** 2 + V_q ** 2)  # equal to Vs
        return V_t

    def bruno_calculate_xy_from_dq(self, delta, d, q):
        """
        Park's transform:
        Compute the xy components from dq components
        Uses the referenceframe of FMilano's
        """
        if isinstance(delta, torch.Tensor):
            sin_d = torch.sin(delta); cos_d = torch.cos(delta)
        else:
            sin_d = np.sin(delta); cos_d = np.cos(delta)
        x = d * cos_d - q * sin_d
        y = d * sin_d + q * cos_d
        return x, y

    def bruno_calculate_dq_from_xy(self, delta, x, y):
        """
        Inverse Park's transform:
        Compute the dq components from xy components
        Uses the referenceframe of FMilano's
        """
        if isinstance(delta, torch.Tensor):
            sin_d = torch.sin(delta); cos_d = torch.cos(delta)
        else:
            sin_d = np.sin(delta); cos_d = np.cos(delta)
        d =  x * cos_d + y * sin_d
        q = -x * sin_d + y * cos_d
        return d, q

    def _algebraic_block(self, delta, e_d_dash, e_q_dash, psi_d_pp, psi_q_pp, v_inf, theta_inf):
        """
        Solve simultaneously for [v_d, v_q, i_d, i_q, psi_d, psi_q] using Milano (15.11), (15.4), (15.15).
        And the infinite bus line equation converted to dq frame.
        Works with numpy or torch (keeps dtype/device).
        """
        # First, define operations that work both with numpy and torch
        is_torch = isinstance(delta, torch.Tensor)
        sin = torch.sin if is_torch else np.sin
        cos = torch.cos if is_torch else np.cos
        solve = torch.linalg.solve if is_torch else np.linalg.solve

        Rl, Xl = self.Rline_mach, self.Xline_mach   # Use machine base values
        ra = self.Ra

        # Use abbreviations for readability
        sind = sin(delta)
        cosd = cos(delta)

        v_inf_x = v_inf * cos(theta_inf)
        v_inf_y = v_inf * sin(theta_inf)

        # Sauer–Pai coefficients (Milano 15.15)
        xd, xd_p, xd_pp = self.Xd, self.X_d, self.X__d
        xq, xq_p, xq_pp = self.Xq, self.X_q, self.X__q
        xl = self.Xl
        gd1 = (xd_pp - xl) / (xd_p - xl)
        gq1 = (xq_pp - xl) / (xq_p - xl)
        gd2 = (xd_p - xd_pp) / ((xd_p - xl) * (xd_p - xl))
        gq2 = (xq_p - xq_pp) / ((xq_p - xl) * (xq_p - xl))

        # Build A y = b in the order [vd, vq, id, iq, psi_d, psi_q]
        #  (1) 0 = ra*id + psi_q + vd
        #  (2) 0 = ra*iq - psi_d + vq
        #  (3) (cosd)*vd - (sind)*vq + (-Rl*cosd+Xl*sind)*id + (+Rl*sind+Xl*cosd)*iq = v_inf_x
        #  (4) (sind)*vd + (cosd)*vq + (-Rl*sind-Xl*cosd)*id + (-Rl*cosd+Xl*sind)*iq = v_inf_y
        #  (5) id = (gd1*e'_q - psi_d + (1-gd1)*psi''_d) / x''_d
        #  (6) iq = (-gq1*e'_d - psi_q + (1-gq1)*psi''_q) / x''_q

        if not is_torch:
            A = np.array([
                [1.0,    0.0,                 ra,                0.0,   0.0, 1.0],
                [0.0,    1.0,                0.0,                 ra,  -1.0, 0.0],
                [cosd, -sind, -Rl*cosd + Xl*sind,  Rl*sind + Xl*cosd,   0.0, 0.0],
                [sind,  cosd, -Rl*sind - Xl*cosd, -Rl*cosd + Xl*sind,   0.0, 0.0],
                [0.0,    0.0,              xd_pp,                0.0,   1.0, 0.0],
                [0.0,    0.0,                0.0,              xq_pp,   0.0, 1.0],
            ])
            b = np.array([
                [0.0],
                [0.0],
                [v_inf_x],
                [v_inf_y],
                [gd1*e_q_dash + (1.0-gd1)*psi_d_pp],
                [-gq1*e_d_dash + (1.0-gq1)*psi_q_pp],
            ])
            sol = solve(A, b)
            return sol[0,0], sol[1,0], sol[2,0], sol[3,0], sol[4,0], sol[5,0]

        # else: Path for torch batches
        # Compute batch shape 
        tensors = [t for t in [delta, e_d_dash, e_q_dash, psi_d_pp, psi_q_pp, v_inf, theta_inf] if isinstance(t, torch.Tensor)]
        batch_shape = torch.broadcast_shapes(*[t.shape for t in tensors]) if tensors else ()

        def AT(x):  # “as tensor” - short version for radability
            return torch.as_tensor(x, dtype=delta.dtype, device=delta.device)

        # Broadcast variables/constants to batch once
        sind = torch.sin(delta).expand(batch_shape)
        cosd = torch.cos(delta).expand(batch_shape)
        v_inf_x = (AT(1.0) * v_inf * torch.cos(theta_inf)).expand(batch_shape)
        v_inf_y = (AT(1.0) * v_inf * torch.sin(theta_inf)).expand(batch_shape)

        ra_t   = AT(ra)
        Rl_t   = AT(Rl)
        Xl_t   = AT(Xl)
        xdpp_t = AT(xd_pp)
        xqpp_t = AT(xq_pp)
        gd1_t  = AT(gd1)
        gq1_t  = AT(gq1)

        # Build A row-by-row (shape [*B, 6, 6])
        row0 = torch.stack([AT(1.0).expand(batch_shape), AT(0.0).expand(batch_shape),
                            ra_t.expand(batch_shape), AT(0.0).expand(batch_shape),
                            AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape)], dim=-1)
        row1 = torch.stack([AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape),
                            AT(0.0).expand(batch_shape), ra_t.expand(batch_shape),
                            AT(-1.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row2 = torch.stack([cosd, -sind,
                            -Rl_t*cosd + Xl_t*sind,
                            Rl_t*sind + Xl_t*cosd,
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row3 = torch.stack([sind,  cosd,
                            -Rl_t*sind - Xl_t*cosd,
                            -Rl_t*cosd + Xl_t*sind,
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row4 = torch.stack([AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape),
                            xdpp_t.expand(batch_shape), AT(0.0).expand(batch_shape),
                            AT(1.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row5 = torch.stack([AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape),
                            AT(0.0).expand(batch_shape), xqpp_t.expand(batch_shape),
                            AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape)], dim=-1)

        A = torch.stack([row0, row1, row2, row3, row4, row5], dim=-2)  # shape: [..., 6, 6]

        # Build b (shape [..., 6, 1]) in one go
        b0 = AT(0.0).expand(batch_shape)
        b1 = AT(0.0).expand(batch_shape)
        b2 = v_inf_x
        b3 = v_inf_y
        b4 = gd1_t*e_q_dash + (AT(1.0)-gd1_t)*psi_d_pp
        b5 = -gq1_t*e_d_dash + (AT(1.0)-gq1_t)*psi_q_pp
        b = torch.stack([b0, b1, b2, b3, b4, b5], dim=-1).unsqueeze(-1)  #  shape: [..., 6, 1]

        sol = torch.linalg.solve(A, b)

        vd, vq, id_, iq_, psi_d, psi_q = (sol[..., i, 0] for i in range(6))
        return vd, vq, id_, iq_, psi_d, psi_q


    def _algebraic_block_simple(self, delta, e_d_dash, e_q_dash, v_inf, theta_inf):
        """
        Solve simultaneously for [v_d, v_q, i_d, i_q, psi_d, psi_q] using Milano (15.11), (15.30)
        Follows the Two-Axis model from Milano's table 15.2
        And the infinite bus line equation converted to dq frame.
        Works with numpy or torch (keeps dtype/device).
        """
        reg_eps = float(getattr(self, "reg_eps", 1e-8))
        # First, define operations that work both with numpy and torch
        is_torch = isinstance(delta, torch.Tensor)
        sin = torch.sin if is_torch else np.sin
        cos = torch.cos if is_torch else np.cos
        solve = torch.linalg.solve if is_torch else np.linalg.solve

        Rl, Xl = self.Rline_mach, self.Xline_mach   # Use machine base values
        ra = self.Ra

        # Use abbreviations for readability
        sind = sin(delta)
        cosd = cos(delta)

        v_inf_x = v_inf * cos(theta_inf)
        v_inf_y = v_inf * sin(theta_inf)

        # Sauer–Pai coefficients (Milano 15.15)
        xd, xd_p = self.Xd, self.X_d
        xq, xq_p = self.Xq, self.X_q

        # Build A y = b in the order [vd, vq, id, iq, psi_d, psi_q]
        #  (1) 0 = ra*id + psi_q + vd
        #  (2) 0 = ra*iq - psi_d + vq
        #  (3) (cosd)*vd - (sind)*vq + (-Rl*cosd+Xl*sind)*id + (+Rl*sind+Xl*cosd)*iq = v_inf_x
        #  (4) (sind)*vd + (cosd)*vq + (-Rl*sind-Xl*cosd)*id + (-Rl*cosd+Xl*sind)*iq = v_inf_y
        #  (5) e'q = vq + ra*iq + xd_p*id
        #  (6) e'd = vd + ra*id - xq_p*iq

        if not is_torch:
            A = np.array([
                [1.0,    0.0,                 ra,                0.0,   0.0, 1.0],
                [0.0,    1.0,                0.0,                 ra,  -1.0, 0.0],
                [cosd, -sind, -Rl*cosd + Xl*sind,  Rl*sind + Xl*cosd,   0.0, 0.0],
                [sind,  cosd, -Rl*sind - Xl*cosd, -Rl*cosd + Xl*sind,   0.0, 0.0],
                [ 0.0,   1.0,               xd_p,                 ra,   0.0, 0.0],
                [ 1.0,   0.0,                 ra,               -xq_p,  0.0, 0.0]
            ])
            b = np.array([
                [0.0],
                [0.0],
                [v_inf_x],
                [v_inf_y],
                [e_q_dash],
                [e_d_dash]
            ])
            # Add tiny regularization to the diagonal
            A = A + reg_eps * np.eye(6, dtype=A.dtype)
            sol = solve(A, b)
            return sol[0,0], sol[1,0], sol[2,0], sol[3,0], sol[4,0], sol[5,0]

        # else: Path for torch batches
        # Compute batch shape 
        tensors = [t for t in [delta, e_d_dash, e_q_dash, v_inf, theta_inf] if isinstance(t, torch.Tensor)]
        batch_shape = torch.broadcast_shapes(*[t.shape for t in tensors]) if tensors else ()

        def AT(x):  # “as tensor” - short version for radability
            return torch.as_tensor(x, dtype=delta.dtype, device=delta.device)

        # Broadcast variables/constants to batch once
        sind = torch.sin(delta).expand(batch_shape)
        cosd = torch.cos(delta).expand(batch_shape)
        v_inf_x = (AT(1.0) * v_inf * torch.cos(theta_inf)).expand(batch_shape)
        v_inf_y = (AT(1.0) * v_inf * torch.sin(theta_inf)).expand(batch_shape)

        ra_t   = AT(ra)
        Rl_t   = AT(Rl)
        Xl_t   = AT(Xl)
        xd_p   = AT(xd_p)
        xq_p   = AT(xq_p)

        # Build A row-by-row (shape [*B, 6, 6])
        row0 = torch.stack([AT(1.0).expand(batch_shape), AT(0.0).expand(batch_shape),
                            ra_t.expand(batch_shape), AT(0.0).expand(batch_shape),
                            AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape)], dim=-1)
        row1 = torch.stack([AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape),
                            AT(0.0).expand(batch_shape), ra_t.expand(batch_shape),
                            AT(-1.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row2 = torch.stack([cosd, -sind,
                            -Rl_t*cosd + Xl_t*sind,
                            Rl_t*sind + Xl_t*cosd,
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row3 = torch.stack([sind,  cosd,
                            -Rl_t*sind - Xl_t*cosd,
                            -Rl_t*cosd + Xl_t*sind,
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row4 = torch.stack([AT(0.0).expand(batch_shape), AT(1.0).expand(batch_shape),
                            xd_p.expand(batch_shape), ra_t.expand(batch_shape),
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)
        row5 = torch.stack([AT(1.0).expand(batch_shape), AT(0.0).expand(batch_shape),
                            ra_t.expand(batch_shape), -xq_p.expand(batch_shape),
                            AT(0.0).expand(batch_shape), AT(0.0).expand(batch_shape)], dim=-1)

        A = torch.stack([row0, row1, row2, row3, row4, row5], dim=-2)  # shape: [..., 6, 6]
        # Add tiny regularization to the diagonal
        A = A + AT(reg_eps) * torch.eye(6, dtype=A.dtype, device=A.device)

        # Build b (shape [..., 6, 1]) in one go
        b0 = AT(0.0).expand(batch_shape)
        b1 = AT(0.0).expand(batch_shape)
        b2 = v_inf_x
        b3 = v_inf_y
        b4 = e_q_dash
        b5 = e_d_dash
        b = torch.stack([b0, b1, b2, b3, b4, b5], dim=-1).unsqueeze(-1)  #  shape: [..., 6, 1]

        sol = torch.linalg.solve(A, b)

        vd, vq, id_, iq_, psi_d, psi_q = (sol[..., i, 0] for i in range(6))
        return vd, vq, id_, iq_, psi_d, psi_q



    def odequations(self, t, x):
        """
        Calculates the derivatives of the state variables for the synchronous machine model.

        Parameters:
            t (float): The current time.
            x (list): A list of state variables, different for each model type.

        Returns:
            list: A list of derivatives, different for each model type.
        """
        # bruno's models written separately:
        if self.model_flag == "SM6_IB_AVR_bruno":
            """
            6-th order SM model from Sauer-Pai with infinite bus and simple AVR
            Returns time derivatives of the state variables
            delta: rotor electrical angle (rad)
            omega: per‑unit rotor speed
            psi_d, psi_q: d-axis stator flux linkage (pu)
            E_d_dash, E_q_dash: d-q transient emfs (pu)
            psi_d_pp, psi_q_pp: d-q subtransient fluxes (pu)
            V_t: terminal voltage magnitude (pu)
            E_f: field voltage (and simplified integrator) (pu)
            """
            (delta, omega, E_d_dash, E_q_dash,
            psi_d_pp, psi_q_pp, V_inf, theta_inf,E_f) = x

            # Solve 6 algebraic states all at once
            V_d, V_q, I_d, I_q, psi_d, psi_q = self._algebraic_block(
                delta, E_d_dash, E_q_dash, psi_d_pp, psi_q_pp, V_inf, theta_inf
            )

            # dynamics: transient and subtransient
            gamma_d1 = (self.X__d - self.Xl) / (self.X_d - self.Xl)
            gamma_q1 = (self.X__q - self.Xl) / (self.X_q - self.Xl)
            gamma_d2 = (self.X_d - self.X__d) / (self.X_d - self.Xl)**2
            gamma_q2 = (self.X_q - self.X__q) / (self.X_q - self.Xl)**2
            dE_q_dash_dt = (1 / self.T_d0) * (
                E_f - E_q_dash - (self.Xd - self.X_d) * (I_d - gamma_d2 * psi_d_pp - (1 - gamma_d1) * I_d + gamma_d2 * E_q_dash)
            )
            dE_d_dash_dt = (1 / self.T_q0) * (
                -E_d_dash + (self.Xq - self.X_q) * (I_q - gamma_q2 * psi_q_pp - (1 - gamma_q1) * I_q - gamma_q2 * E_d_dash)
            )
            dpsi_d_pp_dt = (1 / self.T__d0) * (E_q_dash - psi_d_pp - (self.X_d - self.Xl) * I_d)
            dpsi_q_pp_dt = (1 / self.T__q0) * (-E_d_dash - psi_q_pp - (self.X_q - self.Xl) * I_q)

            # mechanical dynamics - use electrical power Pe = V_d * I_d + V_q * I_q
            Pe = ( V_d * I_d + V_q * I_q )
            #tau_e = psi_d * I_q - psi_q * I_d
            ddelta_dt = self.omega_B * (omega - 1.0)
            #domega_dt = (self.P_m_mach - tau_e - self.D * (omega - 1.0)) / (2 * self.H)
            domega_dt = (self.P_m_mach - Pe - self.D * (omega - 1.0)) / (2 * self.H)

            # AVR dynamics - simple model 1 
            V_t = np.sqrt(V_d**2 + V_q**2) if not(isinstance(V_d, torch.Tensor)) else torch.sqrt(V_d**2 + V_q**2)
            #error = self.Vref - V_t
            #dz_dt = self.K_i * error
            #dE_f_dt = ((self.K_p*error + z) - E_f) / self.T_E
            dE_f_dt = self.Kexc_simple*(self.Vref - V_t)

            # Infinite bus voltage is constant
            dV_inf_dt = 0.0
            dtheta_inf_dt = 0.0

            return [ddelta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, 
                dpsi_d_pp_dt, dpsi_q_pp_dt, dV_inf_dt, dtheta_inf_dt, dE_f_dt]


        if self.model_flag == "SM_two_axis_bruno":
            """
            Two-axis SM model from Sauer-Pai with infinite bus and simple AVR
            Returns time derivatives of the state variables
            delta: rotor electrical angle (rad)
            omega: per‑unit rotor speed
            E_d_dash, E_q_dash: d-q transient emfs (pu)
            V_t: terminal voltage magnitude (pu)
            E_f: field voltage (and simplified integrator) (pu)
            """
            (delta, omega, E_d_dash, E_q_dash, V_inf, theta_inf, E_f) = x

            # Solve 6 algebraic states all at once
            V_d, V_q, I_d, I_q, psi_d, psi_q = self._algebraic_block_simple(
                delta, E_d_dash, E_q_dash, V_inf, theta_inf
            )

            # dynamics: transient and subtransient
            dE_q_dash_dt = (1 / self.T_d0) * (
                E_f + E_q_dash - (self.Xd - self.X_d) * I_d
            )
            dE_d_dash_dt = (1 / self.T_q0) * (
                -E_d_dash + (self.Xq - self.X_q) * I_q
            )

            # mechanical dynamics - use electrical power Pe = V_d * I_d + V_q * I_q
            Pe = ( V_d * I_d + V_q * I_q )
            #tau_e = psi_d * I_q - psi_q * I_d
            ddelta_dt = self.omega_B * (omega - 1.0)
            #domega_dt = (self.P_m_mach - tau_e - self.D * (omega - 1.0)) / (2 * self.H)
            domega_dt = (self.P_m_mach - Pe - self.D * (omega - 1.0)) / (2 * self.H)

            # AVR dynamics - simple model 1 
            V_t = np.sqrt(V_d**2 + V_q**2) if not(isinstance(V_d, torch.Tensor)) else torch.sqrt(V_d**2 + V_q**2)
            #error = self.Vref - V_t
            #dz_dt = self.K_i * error
            #dE_f_dt = ((self.K_p*error + z) - E_f) / self.T_E
            dE_f_dt = self.Kexc_simple*(self.Vref - V_t)

            # Infinite bus voltage is constant
            dV_inf_dt = 0.0
            dtheta_inf_dt = 0.0

            return [ddelta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, 
                    dV_inf_dt, dtheta_inf_dt, dE_f_dt]


        
        # Sauer-Pai model written separately
        
        if self.model_flag == "sauerpai1":
            (delta, omega, e_q, e_d, psi__d, psi__q, vf, vinfty, vinftyang, Xline, Rline) = x

        if isinstance(delta, torch.Tensor):
            # --- TORCH version (NN learning, back/fwd prop.) ---
            vrefff = 1.03
            vf_min = -40.0
            vf_max = 40.0
            vf_limited = torch.clamp(vf, min=vf_min, max=vf_max)

            vx_inf = vinfty * torch.cos(vinftyang)
            vy_inf = vinfty * torch.sin(vinftyang)
    
            gamma_d1 = (self.X__d - self.Xl)/(self.X_d - self.Xl)
            gamma_q1 = (self.X__q - self.Xl)/(self.X_q - self.Xl)
            gamma_d2 = (self.X_d - self.X__d)/((self.X_d - self.Xl)**2)
            gamma_q2 = (self.X_q - self.X__q)/((self.X_q - self.Xl)**2)
    
            cos_d = torch.cos(delta)
            sin_d = torch.sin(delta)
    
            batch_size = delta.shape[0] if delta.ndim > 0 else 1
            A = torch.zeros((batch_size, 6, 6), device=delta.device)
    
            # Matrix A setup
            A[:, 0, 0] = 1.0
            A[:, 0, 2] = self.Ra
            A[:, 0, 5] = 1.0
            A[:, 1, 1] = 1.0
            A[:, 1, 3] = self.Ra
            A[:, 1, 4] = -1.0
            A[:, 2, 2] = self.X__d
            A[:, 2, 4] = 1.0
            A[:, 3, 3] = self.X__q
            A[:, 3, 5] = 1.0
            A[:, 4, 0] = cos_d.squeeze(-1)
            A[:, 4, 1] = -sin_d.squeeze(-1)
            A[:, 4, 2] = (-Rline*cos_d + Xline*sin_d).squeeze(-1)
            A[:, 4, 3] = (Rline*sin_d + Xline*cos_d).squeeze(-1)
            A[:, 5, 0] = sin_d.squeeze(-1)
            A[:, 5, 1] = cos_d.squeeze(-1)
            A[:, 5, 2] = (-Rline*sin_d - Xline*cos_d).squeeze(-1)
            A[:, 5, 3] = (-Rline*cos_d + Xline * sin_d).squeeze(-1)    
    
            b = torch.zeros((batch_size, 6), device=delta.device)
            b[:, 2] = (gamma_d1 * e_q + (1 - gamma_d1) * psi__d).squeeze(-1)
            b[:, 3] = (-gamma_q1 * e_d + (1 - gamma_q1) * psi__q).squeeze(-1)
            b[:, 4] = vx_inf.squeeze(-1)
            b[:, 5] = vy_inf.squeeze(-1)
    
            solution = torch.linalg.solve(A, b)
            vd, vq, id, iq, psid, psiq = [solution[:, i:i+1] for i in range(6)]
    
            vt = torch.sqrt(vd ** 2 + vq ** 2)
            Pe = vd * id + vq * iq
    
            ddeltadt = (omega - 1) * 2 * np.pi * 60
            domegadt = (self.P_m - Pe - self.D * (omega - 1)) / (2 * self.H)
            de_qdt = (-e_q - (self.Xd - self.X_d) * (-gamma_d2 * psi__d + gamma_d1 * id + gamma_d2 * e_q) + vf_limited) / self.T_d0
            de_ddt = (-e_d + (self.Xq - self.X_q) * (-gamma_q2 * psi__q + gamma_q1 * iq - gamma_q2 * e_d)) / self.T_q0
            dpsi__ddt = (-psi__d + e_q - (self.X_d - self.Xl) * id) / self.T__d0
            dpsi__qdt = (-psi__q - e_d - (self.X_q - self.Xl) * iq) / self.T__q0
            dvfdt = self.KA * (vrefff - vt)
            dvinftydt = 0
            dvinftyangdt = 0
            dxlinedt = 0
            drlinedt = 0
    
        else:
            # --- NUMPY version (dataset creation) ---
            vrefff = 1.03
            vf_min = -40.0
            vf_max = 40.0
            vf_limited = np.clip(vf, vf_min, vf_max)
    
            vx_inf = vinfty * np.cos(vinftyang)
            vy_inf = vinfty * np.sin(vinftyang)
    
            gamma_d1 = (self.X__d - self.Xl)/(self.X_d - self.Xl)
            gamma_q1 = (self.X__q - self.Xl)/(self.X_q - self.Xl)
            gamma_d2 = (self.X_d - self.X__d)/((self.X_d - self.Xl)**2)
            gamma_q2 = (self.X_q - self.X__q)/((self.X_q - self.Xl)**2)
    
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)
    
            A = np.array([
                [1, 0, self.Ra, 0, 0, 1],
                [0, 1, 0, self.Ra, -1, 0],
                [0, 0, self.X__d, 0, 1, 0],
                [0, 0, 0, self.X__q, 0, 1],
                [cos_d, -sin_d, -Rline*cos_d + Xline*sin_d, Rline*sin_d + Xline*cos_d, 0, 0], 
                [sin_d, cos_d, -Rline*sin_d - Xline*cos_d, -Rline*cos_d + Xline*sin_d, 0, 0]
            ])    
            b = np.array([
                0,
                0,
                gamma_d1 * e_q + (1 - gamma_d1) * psi__d,
                -gamma_q1 * e_d + (1 - gamma_q1) * psi__q,
                vx_inf,
                vy_inf
            ])
    
            [vd, vq, id, iq, psid, psiq] = np.linalg.solve(A, b)
            vt = np.hypot(vd, vq)
            Pe = vd*id + vq*iq
    
            ddeltadt = (omega - 1) * 2 * np.pi * 60
            domegadt = (self.P_m - Pe - self.D * (omega - 1)) / (2 * self.H)
            de_qdt = (-e_q - (self.Xd - self.X_d) * (-gamma_d2 * psi__d + gamma_d1 * id + gamma_d2 * e_q) + vf_limited) / self.T_d0
            de_ddt = (-e_d + (self.Xq - self.X_q) * (-gamma_q2 * psi__q + gamma_q1 * iq - gamma_q2 * e_d)) / self.T_q0
            dpsi__ddt = (-psi__d + e_q - (self.X_d - self.Xl) * id) / self.T__d0
            dpsi__qdt = (-psi__q - e_d - (self.X_q - self.Xl) * iq) / self.T__q0
            dvfdt = self.KA * (vrefff - vt)
            dvinftydt = 0
            dvinftyangdt = 0
            dxlinedt = 0
            drlinedt = 0

        return [ddeltadt, domegadt, de_qdt, de_ddt, dpsi__ddt, dpsi__qdt, dvfdt, dvinftydt, dvinftyangdt, dxlinedt, drlinedt]
        
        
        
        if self.model_flag=="SM_IB" or self.model_flag=="SM4":
            theta, omega, E_d_dash, E_q_dash = x
        if self.model_flag == "SM6":
            theta, omega, E_d_dash, E_q_dash, E_d_dash_dash, E_q_dash_dash = x
        if self.model_flag=="SM_AVR":
            theta, omega, E_d_dash, E_q_dash, R_F, V_r, E_fd = x
        if self.model_flag=="SM_AVR_GOV":
            theta, omega, E_d_dash, E_q_dash, R_F, V_r, E_fd, P_m, P_sv = x
        if self.model_flag == "SM6_AVR":
            theta, omega, E_d_dash, E_q_dash, E_d_dash_dash, E_q_dash_dash, R_F, V_r, E_fd = x
        if self.model_flag == "SM6_AVR_GOV":
            theta, omega, E_d_dash, E_q_dash, E_d_dash_dash, E_q_dash_dash, R_F, V_r, E_fd, P_m, P_sv = x

        # Calculate currents from algebraic equations
        I_d, I_q = self.calculate_currents(theta, E_d_dash, E_q_dash)

        if (self.model_flag=="SM_AVR" or self.model_flag=="SM_AVR_GOV" or self.model_flag== "SM6_AVR" or self.model_flag== "SM6_AVR_GOV"): # calculate V_t from algebraic equations
            V_t = self.calculate_voltages(theta, I_d, I_q)
        
        # Calculate theta derivative
        dtheta_dt = omega
        
        # Calculate omega derivative
        if self.model_flag=="SM_AVR_GOV" or  self.model_flag=="SM6_AVR_GOV": # calculate omega derivative from algebraic equations
            domega_dt = (self.omega_B / (2 * self.H)) * (P_m - E_d_dash * I_d - E_q_dash * I_q - (self.X_q_dash - self.X_d_dash) * I_q * I_d - self.D * omega)
        else:
            domega_dt = (self.omega_B / (2 * self.H)) * (self.P_m - E_d_dash * I_d - E_q_dash * I_q - (self.X_q_dash - self.X_d_dash) * I_q * I_d - self.D * omega)
        
        # Calculate E_dash derivatives
        if self.model_flag=="SM_IB":
            dE_q_dash_dt = 0
            dE_d_dash_dt = 0
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt]
        
        if self.model_flag=="SM4": 
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + self.E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt]
        
        if self.model_flag == "SM6":
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + self.E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            dE_q_dash_dash_dt = (1 / self.T_d_dash_dash) * (E_q_dash - E_q_dash_dash + I_d * (self.X_d_dash - self.X_d_dash_dash))
            dE_d_dash_dash_dt = (1 / self.T_q_dash_dash) * (E_d_dash - E_d_dash_dash - I_q * (self.X_q_dash - self.X_q_dash_dash))
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dE_d_dash_dash_dt, dE_q_dash_dash_dt]
        
        # Automatic Voltage Regulator (AVR) dynamics 4.46-4.48
        # Exciter and AVR equations

        if (self.model_flag=="SM_AVR" or self.model_flag=="SM_AVR_GOV"):
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            dR_F_dt      = (1 / self.T_F) * (-R_F + (self.K_F / self.T_F) * E_fd)
            
            dV_r_dt     = (1 / self.T_A) * (-V_r + (self.K_A * R_F) - (self.K_A * self.K_F / self.T_F) * E_fd + self.K_A * (self.V_ref - V_t))
            """
            V_r_min = 0.8
            V_r_max = 9
            V_r = V_r.clone()
            dV_r_dt = dV_r_dt.clone()

            lower_limit__V_r_mask = (V_r <= V_r_min) & (dV_r_dt < 0)
            dV_r_dt[lower_limit__V_r_mask] = 0  # Apply condition only where mask is True
            V_r[lower_limit__V_r_mask] = V_r_min

            upper_limit_V_r_mask = (V_r >= V_r_max) & (dV_r_dt > 0)
            dV_r_dt[upper_limit_V_r_mask] = 0
            V_r[upper_limit_V_r_mask] = V_r_max
            """
            dE_fd_dt     = (1 / self.T_E) * (-(self.K_E + 0.098 * np.e**(E_fd*0.55)) * E_fd + V_r)
            
            if self.model_flag=="SM_AVR_GOV":        # Governor equations # recheck it after the meeting
                dP_m_dt  = (1 / self.T_ch) * (-P_m  + P_sv) # 4.110  from dynamics dT_m_dt = - P_m / (2 * H) + P_sv 4.100 + check draw.io
                dP_sv_dt = (1 / self.T_sv) * (-P_sv + self.P_c - (1/self.R_d) *(omega/self.omega_B))
                """
                P_sv_max = 1
                P_sv_min = 0
                P_sv = P_sv.clone()
                dP_sv_dt = dP_sv_dt.clone()

                lower_limit_P_sv_mask = (P_sv <= P_sv_min) & (dP_sv_dt < 0)
                dP_sv_dt[lower_limit_P_sv_mask] = 0
                P_sv[lower_limit_P_sv_mask] = P_sv_min

                upper_limit_P_sv_mask = (P_sv >= P_sv_max) & (dP_sv_dt > 0)
                dP_sv_dt[upper_limit_P_sv_mask] = 0
                P_sv[upper_limit_P_sv_mask] = P_sv_max
                #stop training if P_sv or V_r is out of bounds 
                if torch.any(P_sv < P_sv_min) or torch.any(P_sv > P_sv_max) or torch.any(V_r < V_r_min) or torch.any(V_r > V_r_max):
                    print(min(P_sv), max(P_sv), min(V_r), max(V_r))
                    raise ValueError("P_sv or V_r out of bounds")
                """
                return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt, dP_m_dt, dP_sv_dt]#4.116 recheck it after the meeting
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt]

        if self.model_flag == "SM6_AVR" or self.model_flag == "SM6_AVR_GOV":
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            dE_d_dash_dash_dt = (1 / self.T_q_dash_dash) * (E_d_dash - E_d_dash_dash - I_q * (self.X_q_dash - self.X_q_dash_dash))
            dE_q_dash_dash_dt = (1 / self.T_d_dash_dash) * (E_q_dash - E_q_dash_dash + I_d * (self.X_d_dash - self.X_d_dash_dash))
            dR_F_dt      = (1 / self.T_F) * (-R_F + (self.K_F / self.T_F) * E_fd)
            dV_r_dt      = (1 / self.T_A) * (-V_r + (self.K_A * R_F) - (self.K_A * self.K_F / self.T_F) * E_fd + self.K_A * (self.V_ref - V_t))
            dE_fd_dt     = (1 / self.T_E) * (-(self.K_E + 0.098 * np.e**(E_fd*0.55)) * E_fd + V_r)
            if self.model_flag=="SM6_AVR_GOV":        # Governor equations # recheck it after the meeting
                dP_m_dt  = (1 / self.T_ch) * (-P_m  + P_sv)
                dP_sv_dt = (1 / self.T_sv) * (-P_sv + self.P_c - (1/self.R_d) * omega)
                return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dE_d_dash_dash_dt, dE_q_dash_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt, dP_m_dt, dP_sv_dt]
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dE_d_dash_dash_dt, dE_q_dash_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt]
        



    def odequations_v2(self, t, x):
        """
        Calculates the derivatives of the state variables for the synchronous machine model.

        Parameters:
            t (float): The current time.
            x (list): A list of state variables, different for each model type.

        Returns:
            list: A list of derivatives, different for each model type.
        """
        if self.model_flag=="SM_IB" or self.model_flag=="SM4":
            theta, omega, E_d_dash, E_q_dash = x 
        if self.model_flag == "SM6":
            theta, omega, E_d_dash, E_q_dash, E_d_dash_dash, E_q_dash_dash = x
        if self.model_flag=="SM_AVR":
            theta, omega, E_d_dash, E_q_dash, R_F, V_r, E_fd = x
        if self.model_flag=="SM_AVR_GOV":
            theta, omega, E_d_dash, E_q_dash, R_F, V_r, E_fd, P_m, P_sv = x

        # Calculate currents from algebraic equations
        I_d, I_q = self.calculate_currents(theta, E_d_dash, E_q_dash)

        if (self.model_flag=="SM_AVR" or self.model_flag=="SM_AVR_GOV"): # calculate V_t from algebraic equations
            V_t = self.calculate_voltages(theta, I_d, I_q)
        
        # Calculate theta derivative
        dtheta_dt = omega * self.omega_B
        
        # Calculate omega derivative
        if self.model_flag=="SM_AVR_GOV": # calculate omega derivative from algebraic equations
            domega_dt = (1/ (2 * self.H)) * (P_m - E_d_dash * I_d - E_q_dash * I_q - (self.X_q_dash - self.X_d_dash) * I_q * I_d - self.D * omega * self.omega_B)
        else:
            domega_dt = (1 / (2 * self.H)) * (self.P_m - E_d_dash * I_d - E_q_dash * I_q - (self.X_q_dash - self.X_d_dash) * I_q * I_d - self.D * omega * self.omega_B)
        
        # Calculate E_dash derivatives
        if self.model_flag=="SM_IB":
            dE_q_dash_dt = 0
            dE_d_dash_dt = 0
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt]
        
        if self.model_flag=="SM4":
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + self.E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt]

        if self.model_flag == "SM6":
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + self.E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            dE_q_dash_dash_dt = (1 / self.T_d_dash_dash) * (E_q_dash - E_q_dash_dash + I_d * (self.X_d_dash - self.X_d_dash_dash))
            dE_d_dash_dash_dt = (1 / self.T_q_dash_dash) * (E_d_dash - E_d_dash_dash - I_q * (self.X_q_dash - self.X_q_dash_dash))
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dE_d_dash_dash_dt, dE_q_dash_dash_dt]
        # Automatic Voltage Regulator (AVR) dynamics 
        # Exciter and AVR equations
        if (self.model_flag=="SM_AVR" or self.model_flag=="SM_AVR_GOV"):
            dE_q_dash_dt = (1 / self.T_d_dash) * (- E_q_dash - I_d * (self.X_d - self.X_d_dash) + E_fd)
            dE_d_dash_dt = (1 / self.T_q_dash) * (- E_d_dash + I_q * (self.X_q - self.X_q_dash))
            dR_F_dt      = (1 / self.T_F) * (-R_F + (self.K_F / self.T_F) * E_fd)
            dV_r_dt      = (1 / self.T_A) * (-V_r + (self.K_A * R_F) - (self.K_A * self.K_F / self.T_F) * E_fd + self.K_A * (self.V_ref - V_t))
            dE_fd_dt     = (1 / self.T_E) * (-(self.K_E + 0.098 * np.e**(E_fd*0.55)) * E_fd + V_r)
            
            if self.model_flag=="SM_AVR_GOV":        # Governor equations 
                dP_m_dt  = (1 / self.T_ch) * (-P_m  + P_sv)
                dP_sv_dt = (1 / self.T_sv) * (-P_sv + self.P_c - (1/self.R_d) * omega)
                return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt, dP_m_dt, dP_sv_dt]
            return [dtheta_dt, domega_dt, dE_d_dash_dt, dE_q_dash_dt, dR_F_dt, dV_r_dt, dE_fd_dt]
        
    

    
