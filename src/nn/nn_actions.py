import torch
import torch.nn as nn
import torch.optim as optim
import os
import matplotlib.pyplot as plt
from src.nn.nn_dataset import DataSampler
from src.nn.nn_model import Net, Network, PinnA, FullyConnectedResNet, Kalm
from src.functions import *
from src.nn.early_stopping import EarlyStopping
from src.ode.sm_models_d import SynchronousMachineModels
import wandb
import torch.autograd.functional as func
from src.nn.gradient_based_weighting import PINNWeighting
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset
from pytorch_optimizer import SOAP
import glob


class NeuralNetworkActions():
    """
    A class used to define the actions of the neural network model

    Attributes
    ----------
    cfg (dict) : configuration file
    input_dim (int) : number of input features
    hidden_dim (int) : number of hidden neural network layers
    output_dim (int) : number of output features
    learning_rate (float) : learning rate of the optimizer
    model (Net) : neural network model class
    criterion (nn.Module) : loss function
    optimizer (optim) : optimizer
    scheduler (optim) : learning rate scheduler
    SM_model (SM_modelling) : class for creating the synchronous machine model
    machine_params (dict) : parameters of the synchronous machine
    system_params (dict) : parameters of the power system
    modelling_eq (CreateSolver) : class for solving the synchronous machine model
    flag_for_modelling (bool) : flag for using the synchronous machine model
    device (torch.device) : device to run the model
    
    Methods
    -------
    define_nn_model()
        This function defines the neural network model
    custom_loss(loss_name)
        This function defines the loss function
    custom_optimizer(optimizer_name, learning_rate)
        This function defines the optimizer
    custom_learning_rate(lr_name)
        This function defines the learning rate scheduler
    custom_weight_loss_updated(weight_data, weight_dt, weight_pinn, data_loss, dt_loss, pinn_loss, epoch)
        This function updates the weights of the loss functions
    weight_init(module, init_name)
        This function initializes the weights of the neural network model
    test(x_test)
        This function tests the neural network model
    plot(x_train, y_train, var=0)
        This function plots the data for a specific variable
    plot_all(x_train, y_train)
        This function plots all the data in pairs
    plot_all_dt(x_train, y_train)
        This function plots the derivative of all the data in pairs
    forward_nn(time, no_time)
        This function calculates the output of the neural network model, input is given as time and the other input columns
    forward_pass(x_train)
        This function calculates the output of the neural network model, input is given as the one whole tensor


     
    """
    def __init__(self, cfg, modelling_full): # The modelling equations are used, must be predefined, more choices to be added such as dynamic modelling
        
        # High precision: use 64 bit floats instead of 32
        self.dtype = torch.float64
        torch.set_default_dtype(self.dtype)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        
        self.cfg = cfg
        set_random_seeds(cfg.seed) # set all seeds
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  

        self.modelling_full = modelling_full
        self.data_loader = DataSampler(cfg)
        self.input_dim = self.data_loader.input_dim # The input dimension is the number of input features
        self.output_dim = self.input_dim-1 # The output dimension is the input dimension minus the time column

        self.model = self.define_nn_model() # Create an instance of the class Net
        self.weight_init(self.model, cfg.nn.weight_init) # Initialize the weights of the Net
        self.criterion = self.custom_loss(cfg.nn.loss_criterion) # Define the loss function
        self.criterion_mae = nn.L1Loss() # Define the MAE loss for testing
        self.optimizer = self.custom_optimizer(cfg.nn.optimizer, cfg.nn.lr) # Define the optimizer
        self.scheduler = self.custom_learning_rate(cfg.nn.lr_scheduler) # Define the learning rate scheduler
        
        
        self.SynchronousMachineModels = SynchronousMachineModels(self.cfg) # Create an instance of the class SM_modelling
        
        self.model = self.model.to(self.device, dtype=self.dtype)
        self.early_stopping = EarlyStopping(patience=cfg.nn.early_stopping_patience, verbose=True, delta=cfg.nn.early_stopping_min_delta)
        


    def setup_nn(self):
        self.model = self.define_nn_model() # Create an instance of the class Net
        self.weight_init(self.model, self.cfg.nn.weight_init) # Initialize the weights of the Net
        self.criterion = self.custom_loss(self.cfg.nn.loss_criterion) # Define the loss function
        if self.cfg.nn.optimizer == "Hybrid":  # Define the optimizer
            self.optimizer = self.custom_optimizer("Adam", self.cfg.nn.lr)
            self.optimizer2 = self.custom_optimizer("LBFGS", self.cfg.nn.lr)
        else:
            self.optimizer = self.custom_optimizer(self.cfg.nn.optimizer, self.cfg.nn.lr)
        self.scheduler = self.custom_learning_rate(self.cfg.nn.lr_scheduler) # Define the learning rate scheduler
        self.model = self.model.to(self.device, dtype=self.dtype)
        self.early_stopping = EarlyStopping(patience=self.cfg.nn.early_stopping_patience, verbose=True, delta=self.cfg.nn.early_stopping_min_delta)
        if self.cfg.nn.update_weight_method=="ReLoBRaLo":
            self.relobralo_loss = ReLoBRaLoLoss()
        return


    def define_nn_model(self):
        """
        This function defines the neural network model
        """
        print("Selected deep learning model: ",self.cfg.nn.type)
        if self.cfg.nn.type == "KAN": # Static architecture of the neural network
            print(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim)
            model = Kalm(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim, self.cfg.nn.hidden_layers)
            # model.speed()
        elif self.cfg.nn.type == "StaticNN": # Static architecture of the neural network
            model = Net(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim)
        elif self.cfg.nn.type == "DynamicNN" or self.cfg.nn.type == "PinnB" or self.cfg.nn.type == "PinnA": # Dynamic architecture of the neural network
            model = Network(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim, self.cfg.nn.hidden_layers)
        elif self.cfg.nn.type == "PinnAA": # Dynamic architecture of the neural network with the PinnA architecture for the output
            model = PinnA(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim, self.cfg.nn.hidden_layers)
        elif self.cfg.nn.type == "ResNet":
            num_blocks=2
            num_layers_per_block=2
            model = FullyConnectedResNet(self.input_dim, self.cfg.nn.hidden_dim, self.output_dim, num_blocks, num_layers_per_block)
        else:
            raise Exception("NN type not found")
        return model

    def custom_loss(self, loss_name):
        """
        This function defines the loss function
        
        Args:
            loss_name (str): name of the loss function
        
        Returns:
            criterion (nn.Module): loss function
        """
        if loss_name == 'MSELoss': # Mean Squared Error Loss
            criterion = nn.MSELoss()
        elif loss_name == 'L1Loss': # Mean Absolute Error Loss
            criterion = nn.L1Loss()
        elif loss_name == 'SmoothL1Loss': # Huber Loss
            criterion = nn.SmoothL1Loss()
        else:
            raise Exception("Loss not found")
        return criterion
        
    def custom_optimizer(self, optimizer_name, learning_rate):
        """
        This function defines the optimizer

        Args:
            optimizer_name (str): name of the optimizer
            learning_rate (float): learning rate of the optimizer
        
        Returns:
            optimizer (optim): optimizer
        """
        if optimizer_name == 'Adam':
            optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'Adam_decay':
            optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=0.0001)
        elif optimizer_name == 'SGD':
            optimizer = optim.SGD(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'RMSprop':
            optimizer = optim.RMSprop(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'LBFGS':
            optimizer = optim.LBFGS(self.model.parameters(), lr=learning_rate, line_search_fn='strong_wolfe')
        # >>> NEW <<<
        elif optimizer_name == 'SOAP':
            # optional per-optimizer settings under cfg.nn.soap (see section 4)
            scfg = getattr(self.cfg.nn, 'soap', {})
            return SOAP(
                self.model.parameters(),
                lr=learning_rate,
                betas=tuple(scfg.get('betas', (0.95, 0.95))),
                weight_decay=scfg.get('weight_decay', 0.01),
                precondition_frequency=scfg.get('precondition_frequency', 10),
                max_precond_dim=scfg.get('max_precond_dim', 10000),
                merge_dims=scfg.get('merge_dims', False),
                precondition_1d=scfg.get('precondition_1d', False),
                normalize_grads=scfg.get('normalize_grads', False),
                # data_format='channels_first' and correct_bias=True are SOAP defaults
        )
        else:
            raise Exception("Optimizer not found")
        return optimizer
        
    def custom_learning_rate(self, lr_name): # Choose between "StepLR", "MultiStepLR", "ExponentialLR", "ReduceLROnPlateau
        """
        This function defines the learning rate scheduler

        Args:
            lr_name (str): name of the learning rate scheduler

        Returns:
            scheduler (optim): learning rate scheduler
        """
        if lr_name == 'StepLR':
            scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1000, gamma=0.1)
        elif lr_name == 'MultiStepLR':
            scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=[1000,10000], gamma=0.1)
        elif lr_name == 'ExponentialLR':
            scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.99)
        elif lr_name == 'ReduceLROnPlateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1, patience=10, verbose=True)
        elif lr_name == 'No_scheduler':
            scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=1)
        else:
            raise Exception("Learning rate not found")
        return scheduler
        


    def weight_init(self,module, init_name):
        """
        This function initializes the weights of the neural network model
        
        Args:
            module (Net): neural network model
            init_name (str): name of the initialization method
        """
        for m in module.modules():
            if type(m) == nn.Linear:
                if init_name == 'xavier_normal':
                    nn.init.xavier_normal_(m.weight)
                elif init_name == 'xavier_uniform':
                    nn.init.xavier_uniform_(m.weight)
                elif init_name == 'kaiming_normal':
                    nn.init.kaiming_normal_(m.weight)
                elif init_name == 'kaiming_uniform':
                    nn.init.kaiming_uniform_(m.weight)
                elif init_name == 'normal':
                   pass
                else:
                    raise Exception("Initialization not found")
        return
        

    def test(self, x_test):
        """
        This function tests the neural network model

        Args:
            x_test (torch.Tensor): input data

        Returns:
            y_pred (torch.Tensor): predicted output data
        """
        self.model.eval()
        x_test = x_test.to(self.device, dtype=self.dtype)  # <- guard
        with torch.no_grad():
            y_pred = self.forward_pass(x_test)
        return y_pred


    

        
    def forward_nn(self, time, no_time):
        """
        This function calculates the output of the neural network model, input is given as time and the other input columns
        """
        x_train = torch.cat((time, no_time), 1)
        y_pred = self.model.forward(x_train)
        y_pred = self.data_loader.detransform_output(y_pred)
        if self.cfg.nn.type == "PinnA":
            return no_time + y_pred*time
        if self.cfg.nn.type == "PinnB":
            return no_time + y_pred
        if self.cfg.nn.type in ["DynamicNN", "PinnAA", "ResNet", "KAN"]:
            return y_pred
        else:
            raise Exception('Enter valid NN type! (zeroth_order or first_order')
    

            
    def forward_pass(self, x_train):
        """
        This function calculates the output of the neural network model, input is given as time and the other input columns
        """
        time = x_train[:,0].unsqueeze(1) # get the time column
        no_time = x_train[:,1:]
        y_pred = self.model.forward(x_train)
        y_pred = self.data_loader.detransform_output(y_pred)
        if self.cfg.nn.type == "PinnA":
            return no_time + y_pred*time
        if self.cfg.nn.type == "PinnB":
            return no_time + y_pred
        if self.cfg.nn.type in ["DynamicNN", "PinnAA", "ResNet","KAN"]:
            return y_pred
        else:
            raise Exception('Enter valid NN type! (zeroth_order or first_order')
        
    def derivative(self, y, t, retain_graph: bool = True):
        """
        This function calculates the derivative of the model at d_y/d_t
        y1-y0 = dy_dt * (t1-t0), where t1-t0 = dt = 0.1001 for 1000 time intervals
        in order to crosscheck the results, I will calculate the derivative of the output of the model
        and compare it with the derivative of the output of the model
        """
        # NEW update:
        """
        d(y)/d(t) using a sum() to avoid allocating grad_outputs the size of y.
        Set keep_for_more=True only if we call more autograd.grad() on the same graph.
        """
        return torch.autograd.grad(
            y.sum(), t,
            create_graph=True,
            retain_graph=True,
        )[0]
        #dy = torch.autograd.grad(y, t, grad_outputs = torch.ones_like(y), create_graph=True, retain_graph=True)[0]
        #return dy

    
    def calculate_autograd22(self, x_train):
        """
        This function calculates the output of the neural network model and the derivative of the output using the derivative function
        """
        #time = (x_train[:,0].unsqueeze(1)
        #       .to(self.device, dtype=self.dtype)
        #       .clone().detach().requires_grad_(True)) # get the time column
        #no_time = x_train[:,1:].to(self.device, dtype=self.dtype) # get the input columns
        #y = self.forward_nn(time=time, no_time = no_time)
        #u = []
        #for i in range(y.shape[1]):
        #    u.append(self.derivative(y[:,i], time))
        #u_all = torch.cat(u, 1)
        #return y, u_all
        # x_train must already have requires_grad_(True) set by the caller
        time    = x_train[:, 0:1]                 # no clone/detach
        no_time = x_train[:, 1:]
        y = self.forward_nn(time=time, no_time=no_time)

        grads = []
        D = y.shape[1]
        for i in range(D):
            grads.append(self.derivative(y[:, i], time))
        u_all = torch.cat(grads, dim=1)
        return y, u_all

        
    
    def calculate_autograd(self, x_train):
        """
        This function calculates the output of the neural network model and the derivative of the output 
        """
        time = x_train[:,0].unsqueeze(1).to(self.device, dtype=self.dtype) # get the time column SOSOSO check if x_train[1:,0] is required 
        no_time = x_train[:,1:].to(self.device, dtype=self.dtype) # get the input columns
        y, dy_dt = torch.autograd.functional.jvp( # calculate the jacobian vector product
            func=lambda t: self.forward_nn(time=t, no_time = no_time), inputs=time ,v=torch.ones_like(time), create_graph=True, retain_graph=True)
        return y, dy_dt
    
    def calculate_from_ode(self, output):
        """
        This function calculates the output(dy/dt) of the synchronous machine model for the given input y
        (forced to double precision).
        """
        # Ensure the input to the ODE is in float64 on the correct device
        output = output.to(self.device, dtype=torch.float64)

        # Call the selected ODE with float64 inputs
        split_out = output.split(split_size=1, dim=1)
        if self.cfg.modelling_method:
            y_processed = self.modelling_full.odequations(0, split_out)
        else:
            y_processed = self.modelling_full.odequations_v2(0, split_out)

        # Make every returned component float64 on the right device and correct shape
        proc = []
        for yi in y_processed:
            if torch.is_tensor(yi):
                t = yi.to(self.device, dtype=torch.float64)
                if t.dim() == 0:         # scalar tensor -> expand to (N,1)
                    t = t.expand(output.shape[0]).reshape(-1, 1)
                elif t.dim() == 1:       # (N,) -> (N,1)
                    t = t.unsqueeze(1)
            else:
                # numeric constant (e.g., int/float)
                t = torch.tensor(yi, device=self.device, dtype=torch.float64).repeat(output.shape[0]).unsqueeze(1)
            proc.append(t)

        y_processed = torch.cat(proc, 1)

        return y_processed

    
    def calculate_point_grad2(self, x_train, y_train):
        """
        This function calculates the pinn loss either for collocation points or for data points
        """
        #autograd
        #y_hat, dy_dt = self.calculate_autograd(x_train)
    
        y_hat, dy_dt = self.calculate_autograd22(x_train) # calculate the output of the model and the derivative of the output
        #ode
        if y_train is None: # collocation points
            y_processed = self.calculate_from_ode(y_hat)
            return dy_dt , y_processed
        else:
            y_processed = self.calculate_from_ode(y_train) # data points
            return y_hat, dy_dt , y_processed
        
    def folder_name_f2(self,cfg):
        weight_data, weight_dt, weight_pinn, weight_pinn_ic = cfg.nn.weighting.weights

        self.weight_data = weight_data
        self.weight_dt = weight_dt
        self.weight_pinn = weight_pinn
        self.weight_pinn_ic = weight_pinn_ic

        if weight_data == weight_dt == 0:
            if weight_pinn >0 and weight_pinn_ic > 0:
                folder_name = "pinn_ic"
            elif weight_pinn > 0:
                folder_name = "pinn"
        if weight_dt == weight_pinn == 0:
            if weight_data > 0:
                folder_name = "data_ic" if weight_pinn_ic > 0 else "data" #only data
        elif weight_data == 0:
            if weight_dt > 0 and weight_pinn > 0:
                folder_name = "dt_pinn" if weight_pinn_ic == 0 else None #only ode loss
        elif weight_dt > 0 and weight_pinn > 0:
            folder_name = "data_dt_pinn_ic" if weight_pinn_ic > 0 else "data_dt_pinn" #all or no pinn_ic
        elif weight_dt > 0 and weight_pinn == weight_pinn_ic == 0:
            folder_name = "data_dt" #only data and dt
        elif weight_data == 0 and weight_pinn > 0:
            folder_name = "pinn_ic" if weight_pinn_ic > 0 else "pinn" # pinn_ic or only collocation- pinn loss
        else:
            raise Exception("Folder name not found")
        
        if not folder_name:
            raise Exception("Folder name not found")

        return folder_name
    
    

    def update_loss_weights(self, old_weight_data, old_weight_dt, old_weight_pinn, old_weight_pinn_ic, loss_data, loss_dt, loss_pinn, loss_pinn_ic, epoch):
        if self.cfg.nn.weighting.update_weight_method=="Static":
            return old_weight_data, old_weight_dt, old_weight_pinn, old_weight_pinn_ic
        
        elif self.cfg.nn.weighting.update_weight_method=="ReLoBRaLo": #SOS needs fix if this methos is adapted everywhere
            result = self.relobralo_loss(loss_data, loss_dt, loss_pinn, loss_pinn_ic, old_weight_data, old_weight_dt, old_weight_pinn, old_weight_pinn_ic)
            new_weight_data, new_weight_dt, new_weight_pinn, new_weight_pinn_ic = result
            return new_weight_data, new_weight_dt, new_weight_pinn, new_weight_pinn_ic
        
        elif self.cfg.nn.weighting.update_weight_method=="Dynamic":
            alpha_max = torch.tensor(0.2, device=self.device, dtype=self.dtype)
            epochs_to_tenfold = (self.update_weights_freq if self.cfg.nn.optimizer == "LBFGS"
                                 else self.update_weights_freq*20)
            epoch_factor = torch.tensor(10.0 ** (epoch / epochs_to_tenfold),
                                        device=self.device, dtype=self.dtype)
            new_weight_data = torch.min(alpha_max, torch.as_tensor(self.weight_data, device=self.device, dtype=self.dtype) * epoch_factor)
            new_weight_dt   = torch.min(alpha_max, torch.as_tensor(self.weight_dt,   device=self.device, dtype=self.dtype) * epoch_factor)
            new_weight_pinn = torch.min(alpha_max, torch.as_tensor(self.weight_pinn, device=self.device, dtype=self.dtype) * epoch_factor)
            new_weight_pinn_ic = torch.min(alpha_max, torch.as_tensor(self.weight_pinn_ic, device=self.device, dtype=self.dtype) * epoch_factor)
            return new_weight_data, new_weight_dt, new_weight_pinn, new_weight_pinn_ic
        
        elif self.cfg.nn.weighting.update_weight_method=="Sam":
            soft_attention_weights = old_weight_data, old_weight_dt, old_weight_pinn, old_weight_pinn_ic
            if epoch % self.update_weights_freq == 0:
                with torch.no_grad():
                    if self.wandb_run is not None:
                        log_data = {f"soft_attention_weights {i}": soft_attention_weights[i] for i in range(4)}
                        log_data.update({f"soft_attention_weights grad{i}": soft_attention_weights.grad[i] for i in range(4)})
                        log_data["epoch"] = epoch
                        self.wandb_run.log(log_data)
                    epsilon = 1e-8
                    soft_attention_weights += self.weight_mask*0.1/(soft_attention_weights.grad + epsilon)
                    soft_attention_weights.grad.zero_()
                new_weight_data, new_weight_dt, new_weight_pinn, new_weight_pinn_ic = soft_attention_weights
                return new_weight_data, new_weight_dt, new_weight_pinn, new_weight_pinn_ic
            else:
                return old_weight_data, old_weight_dt, old_weight_pinn, old_weight_pinn_ic
        
        elif self.cfg.nn.update_weight_method=="NTK":
            raise Exception("Not Implemented")
        ########### Add more methods KAN here ###########
        else:
            raise Exception("Weight update method not found")

    def initialize_loss_weights(self, weight_data, weight_dt, weight_pinn, weight_pinn_ic):
        if self.cfg.nn.weighting.update_weight_method=="Sam":
            self.soft_attention_weights = torch.nn.Parameter(torch.tensor([weight_data,weight_dt,weight_pinn,weight_pinn_ic], device=self.device, dtype=self.dtype, requires_grad=True))
            self.weight_mask = torch.tensor([weight_data, weight_dt, weight_pinn, weight_pinn_ic],
                                         device=self.device, dtype=self.dtype)
            self.weight_mask = torch.where(self.weight_mask == 0,
                                       torch.tensor(0.0, device=self.device, dtype=self.dtype),
                                       torch.tensor(1.0, device=self.device, dtype=self.dtype))
            self.update_weights_freq = self.cfg.nn.weighting.update_weights_freq

        if self.cfg.nn.weighting.update_weight_method=="ReLoBRaLo":
            self.relobralo_loss = ReLoBRaLoLoss()

        if self.cfg.nn.weighting.update_weight_method=="Dynamic":
            self.update_weights_freq = self.cfg.nn.weighting.update_weights_freq

        self.weight_data = weight_data
        self.weight_dt = weight_dt
        self.weight_pinn = weight_pinn
        self.weight_pinn_ic = weight_pinn_ic
        return

    def compute_ntk_jacrev(self, x):
        """
        Compute the Neural Tangent Kernel (NTK) using torch.func.jacrev.
    
        Args:
            model: The neural network model (PINN).
            x: Input data of shape (n_samples, input_dim).
    
        Returns:
            ntk: The NTK matrix of shape (n_samples, n_samples).
        """
        #
    
        # Get model parameters as a dictionary {name: param}
        params = {name: param for name, param in self.model.named_parameters()}
        y, dy = self.calculate_autograd22(x)
        y_processed = self.modelling_full.odequations(0, y.split(split_size=1, dim=1))

        """
        def model_fn(params, x):
            x.requires_grad = True
            # Call the entire model and handle residuals here
            pred = func.functional_call(model, params, (x,))
            if res == 1:
                delta = pred[:, 0:1]
                delta_t = torch.autograd.grad(delta, x, torch.ones_like(delta), retain_graph=True, create_graph=True)[0]
                omega = pred[:, 1:2]
                return delta_t - omega
            elif res == 2:
                delta = pred[:, 0:1]
                omega = pred[:, 1:2]
                V = pred[:, 2:3]
                omega_t = torch.autograd.grad(omega, x, torch.ones_like(omega), retain_graph=True, create_graph=True)[0]
                Pe = system.E * V * torch.sin(delta)
                Pm_t = 1.0 + 0.5 * torch.sin(10 * x)
                return omega_t - (Pm_t - Pe - system.D * omega) / system.M
            elif res == 3:
                delta = pred[:, 0:1]
                V = pred[:, 2:3]
                V_t = torch.autograd.grad(V, x, torch.ones_like(V), retain_graph=True, create_graph=True)[0]
                return V_t - (system.V_ref - V + system.k * torch.sin(delta)) / system.tau
            else:
                return pred
        """
        r = dy-y_processed
        # extend r with y
        #r = torch.cat((r, y), dim=1)

        # Compute the Jacobian of the output with respect to the parameters for the entire batch
        jac_fn = func.jacrev(r, argnums=0)  # Derivative w.r.t. model parameters
    
        # Evaluate the Jacobian
        x.requires_grad = True
        jacobians = jac_fn(params, x)
    
        # Flatten each Jacobian and concatenate them along the second dimension
        jac_flattened = torch.cat([jac.view(jac.shape[0], -1) for jac in jacobians.values()], dim=1)
    
        # Compute NTK as J(x) @ J(x)^T
        ntk = jac_flattened @ jac_flattened.T
    
        return ntk
        
    '''
    def pinn_train(self, weight_data, weight_dt, weight_pinn, weight_pinn_ic, perc_of_data, perc_of_col_data, num_of_skip_data_points, num_of_skip_col_points, num_of_skip_val_points, wandb_run=None):
        """
        This function trains the neural network model

        Args:
            x_train (torch.Tensor): input data
            y_train (torch.Tensor): output data
            num_epochs (int): number of epochs
        """
        x_train, y_train, x_train_col, x_train_col_ic, y_train_col_ic, x_val, y_val = self.define_train_val_data2(perc_of_data, perc_of_col_data, num_of_skip_data_points, num_of_skip_col_points, num_of_skip_val_points) # define the training and validation data
        if self.cfg.nn.type == "PinnA":
            y_train = y_train[x_train[:,0]!=0].clone().detach().to(self.device) # remove the 0 time  from the output data
            x_train = x_train[x_train[:,0]!=0].clone().detach().to(self.device).requires_grad_(True) # remove the 0 time  from the input data
            x_train_col = x_train_col[x_train_col[:,0]!=0].clone().detach().to(self.device).requires_grad_(True) # remove the 0 time from the input data
            #keep only the columns without time

        x_train = self.transform_input(x_train) # transform the input data according to the respective chosen input_transform method 
        x_train_col = self.transform_input(x_train_col) # transform the input data according to the respective chosen input_transform method
        x_val = self.transform_input(x_val) # transform the input data according to the respective chosen input_transform method
        x_train_col_ic = self.transform_input(x_train_col_ic) # transform the input data according to the respective chosen input_transform method

        #y_train_tf = self.transform_output(y_train) # transform the output data according to the respective chosen output_transform method
        
        print("Number of labeled training data: ", x_train.shape[0], " number of collocation points: ", x_train_col.shape[0], " number of collocation points ic: ", x_train_col_ic.shape[0], " number of validation data: ", x_val.shape[0])
        folder_name=self.folder_name_f2(weight_data,weight_dt,weight_pinn,weight_pinn_ic)
        os.makedirs(os.path.join(self.cfg.dirs.model_dir, folder_name),exist_ok=True)
        self.wandb_run = wandb_run
        
        self.initialize_loss_weights(weight_data, weight_dt, weight_pinn, weight_pinn_ic)

        
        print("getting in training")

        for epoch in range(self.cfg.nn.num_epochs):
            # training
            self.model.train() # set the model to training mode

            def closure():
                self.optimizer.zero_grad() # zero the gradients
                output, dydt0, ode0 = self.calculate_point_grad2(x_train, y_train) # calculate nn output and its gradient for the data points, and the ode solution for the target y_train
                dydt1, ode1 = self.calculate_point_grad2(x_train_col, None) # calculate nn output gradient for the collocation points, and the ode solution for the nn output
                output_col0 = self.forward_pass(x_train_col_ic) # calculate the nn output for the collocation points with time 0
                loss_data = self.criterion(output, y_train) # calculate the data loss
                loss_dt = [self.criterion(dydt0[:, i], ode0[:, i]) for i in range(dydt0.shape[1])]
                loss_pinn = [self.criterion(dydt1[:, i], ode1[:, i]) for i in range(dydt1.shape[1])]
                loss_pinn_ic = self.criterion(output_col0, y_train_col_ic)

                # Update the weights of the loss functions
                if self.cfg.nn.weighting.update_weight_method=="Dynamic":
                    self.weight_data, self.weight_dt, self.weight_pinn, self.weight_pinn_ic = self.update_loss_weights(weight_data, weight_dt, weight_pinn, weight_pinn_ic, loss_data, loss_dt, loss_pinn, loss_pinn_ic, epoch)
                elif self.cfg.nn.weighting.update_weight_method=="Sam":
                    self.weight_data, self.weight_dt, self.weight_pinn, self.weight_pinn_ic = (self.soft_attention_weights[0], self.soft_attention_weights[1], self.soft_attention_weights[2], self.soft_attention_weights[3])
                else: # Static or ReLoBRaLo
                    self.weight_data, self.weight_dt, self.weight_pinn, self.weight_pinn_ic = self.update_loss_weights(self.weight_data, self.weight_dt, self.weight_pinn, self.weight_pinn_ic, loss_data, loss_dt, loss_pinn, loss_pinn_ic, epoch)

                
                loss_total = (loss_data * self.weight_data
                              + torch.mean(torch.stack(loss_dt))   * self.weight_dt
                              + torch.mean(torch.stack(loss_pinn)) * self.weight_pinn
                              + loss_pinn_ic * self.weight_pinn_ic)

                self.loss_total_scalar    = float(loss_total.detach())
                self.loss_data_scalar     = float(loss_data.detach())
                self.loss_dt_scalar       = float(torch.mean(torch.stack(loss_dt)).detach())
                self.loss_pinn_scalar     = float(torch.mean(torch.stack(loss_pinn)).detach())
                self.loss_pinn_ic_scalar  = float(loss_pinn_ic.detach())
                
                loss_total.backward() # backpropagate the total weighted loss
                
                return loss_total
            
            #self.optimizer.step(closure) # update the weights of the model
            try:
                # LBFGS-style
                self.optimizer.step(closure)
            except TypeError:
                # Adam/SOAP-style
                _ = closure()          # does zero_grad(), backward()
                self.optimizer.step()
            """
            if self.optimizer != "LBFGS":
                self.scheduler.step()
            """
                #print scheduler.get_last_lr()

            # Validation
            
            self.model.eval()
            with torch.no_grad():
                #output, dydt0, ode0 = self.calculate_point_grad2(x_train, y_train)
                val_outputs, val_dydt0, val_ode0 = self.calculate_point_grad2(x_val, y_val)
                # add the losses
                loss_val_data = self.criterion(val_outputs, y_val)
                loss_val_physics = [self.criterion(val_dydt0[:, i], val_ode0[:, i]) for i in range(val_dydt0.shape[1])]
                mean_loss_val_physics = torch.mean(torch.stack(loss_val_physics))
                
                val_loss = loss_val_data.item() 
                val_dt_loss = mean_loss_val_physics.item() 


            if (epoch + 1) % 1 == 0:
                # log some plots to wandb
                if wandb_run is not None:
                    self.log_plot(val_outputs, y_val, epoch, wandb_run,x_val)
                
                #print(f'Epoch [{epoch+1}/{self.cfg.nn.num_epochs}], Loss: {self.loss_total.item():.4f}, Loss_data: {self.loss_data.item():.4f}, Loss_dt: {self.loss_dt.item():.4f}, Loss_pinn: {self.loss_pinn.item():.4f} , Loss_pinn_ic : {self.loss_pinn_ic.item():.4f}', val_loss)
                print(f'Epoch [{epoch+1}/{self.cfg.nn.num_epochs}], '
                      f'Loss: {self.loss_total_scalar:.4f}, '
                      f'Loss_data: {self.loss_data_scalar:.4f}, '
                      f'Loss_dt: {self.loss_dt_scalar:.4f}, '
                      f'Loss_pinn: {self.loss_pinn_scalar:.4f}, '
                      f'loss_currents: {self.loss_currents_scalar:.4f} , '
                      f'Loss_pinn_ic: {self.loss_pinn_ic_scalar:.4f}',
                      val_loss, val_dt_loss)


            # log all the losses for the epoch to wandb 
            save_iteration = 500 if self.cfg.nn.optimizer == "LBFGS" else 10000 # 20 iterations within the optimizer ->500*20 = 10000
            if (epoch + 1) % save_iteration == 0:
                
                name = f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_{self.cfg.dataset.transform_output}_{weight_data}_{weight_dt}_{weight_pinn}_{weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}.pth"

                self.save_model(os.path.join(folder_name, name))

            if self.cfg.nn.early_stopping:
                self.early_stopping(val_loss, self.model)
                if self.early_stopping.early_stop:
                    print("Early stopping")
                    self.early_stopping.save_checkpoint(val_loss, self.model)
                    break

        if self.early_stopping.early_stop == True or (epoch + 1) % save_iteration != 0:
            name = f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_{self.cfg.dataset.transform_output}_{weight_data}_{weight_dt}_{weight_pinn}_{weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}.pth"
            self.save_model(os.path.join(folder_name, name))
        
            if wandb_run is not None:
                    log_data = {
                        "Val_loss": val_loss,
                        #"Loss": self.loss_total.item(),
                        #"Loss_data": self.loss_data.item(),
                        #"Loss_dt": self.loss_dt,
                        #"Loss_pinn": self.loss_pinn,
                        #"Loss_pinn_ic": self.loss_pinn_ic,
                        "Loss": self.loss_total_scalar,
                        "Loss_data": self.loss_data_scalar,
                        "Loss_dt": self.loss_dt_scalar,
                        "Loss_pinn": self.loss_pinn_scalar,
                        "Loss_pinn_ic": self.loss_pinn_ic_scalar,
                        "Weight_data": self.weight_data,
                        "Weight_dt": self.weight_dt,
                        "Weight_pinn": self.weight_pinn,
                        "Weight_pinn_ic": self.weight_pinn_ic,
                        "epoch": epoch
                    }
                    wandb_run.log(log_data)

        
        self.final_name = os.path.join(folder_name, f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_{self.cfg.dataset.transform_output}_{weight_data}_{weight_dt}_{weight_pinn}_{weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}")
        total_test_loss =  self.test_model(0,500,wandb_run)
        return 
    '''
    
    def calc_adapt_criterion_loss(self, x_train, y_train, output):
        """
        This function calculates the loss with the adaptive criterion
        """
        if self.cfg.nn.time_factored_loss == True:
            time = x_train[:,0].unsqueeze(1) # get the time column
            end_time = torch.as_tensor([self.cfg.time], device=self.device, dtype=self.dtype)
            time_factor = end_time - time
            self.criterion2 = self.criterion.__class__(reduction='none')
            # Calculate element-wise L1 loss and then scale by time factor
            base_loss = self.criterion2(y_train, output) * time_factor # L1 loss
            #base_loss = base_loss  # Scale by time factor
            # calculate the mean of the loss per column
            loss_list = [base_loss[:, i].mean() for i in range(y_train.shape[1])]
            return base_loss.mean(), loss_list # Aggregate the loss
        else:
            loss_list = [self.criterion(y_train[:, i], output[:, i]) for i in range(y_train.shape[1])]
            return torch.mean(torch.stack(loss_list)), loss_list

    
    def currents_from_states(self, states: torch.Tensor):
        """
        Solve the SM6_IB_AVR_bruno algebraic block for (vd, vq, id, iq, psi_d, psi_q)
        from batched states and return (id, iq).

        States shape: (B, 10) or (10,)
          Order (bruno model):
            [0] delta
            [1] omega            (unused here)
            [2] E_d_dash         (e'_d)
            [3] E_q_dash         (e'_q)
            [4] psi_d_pp         (psi''_d)
            [5] psi_q_pp         (psi''_q)
            [6] V_inf            (infinite bus magnitude)
            [7] theta_inf        (infinite bus angle)
            [8] V_r              (unused here)
            [9] E_f              (unused here)

        Returns:
          currents: Tensor (B, 2) with columns [id, iq]
        """
        if not isinstance(states, torch.Tensor):
            raise TypeError("Input must be torch.Tensor")

        # Ensure 2D (B, 10)
        if states.ndim == 1:
            states = states.unsqueeze(0)
        B = states.size(0)
        device, dtype = states.device, states.dtype

        # Unpack according to new model
        delta     = states[:, 0]
        # omega   = states[:, 1]   # unused here
        E_d_dash  = states[:, 2]
        E_q_dash  = states[:, 3]
        psi_d_pp  = states[:, 4]
        psi_q_pp  = states[:, 5]
        V_inf     = states[:, 6]
        theta_inf = states[:, 7]
        # V_r     = states[:, 8]   # unused
        # E_f     = states[:, 9]   # unused

        # Parameters on correct device/dtype
        Ra   = torch.as_tensor(0.0025,   device=device, dtype=dtype)
        Xl   = torch.as_tensor(0.2,   device=device, dtype=dtype)
        #Xd   = torch.as_tensor(1.8,   device=device, dtype=dtype) # not used
        X_d  = torch.as_tensor(0.3,  device=device, dtype=dtype)
        X__d = torch.as_tensor(0.25, device=device, dtype=dtype)
        #Xq   = torch.as_tensor(1.7,   device=device, dtype=dtype) # not used
        X_q  = torch.as_tensor(0.55,  device=device, dtype=dtype)
        X__q = torch.as_tensor(0.25, device=device, dtype=dtype)

        Rline = torch.as_tensor(0.05220049160809673, device=device, dtype=dtype)
        Xline = torch.as_tensor(0.10021371065042028, device=device, dtype=dtype)

        # Infinite bus in xy components
        vx_inf = V_inf * torch.cos(theta_inf)
        vy_inf = V_inf * torch.sin(theta_inf)

        # Sauer–Pai gammas (Milano 15.15)
        gamma_d1 = (X__d - Xl) / (X_d - Xl)
        gamma_q1 = (X__q - Xl) / (X_q - Xl)

        # Trig
        cosd = torch.cos(delta)
        sind = torch.sin(delta)

        # Build A: (B, 6, 6) for unknowns [vd, vq, id, iq, psi_d, psi_q]
        A = states.new_zeros((B, 6, 6))

        # (1) 0 = Ra*id + psi_q + vd
        A[:, 0, 0] = 1.0         # vd
        A[:, 0, 2] = Ra          # id
        A[:, 0, 5] = 1.0         # psi_q

        # (2) 0 = Ra*iq - psi_d + vq
        A[:, 1, 1] = 1.0         # vq
        A[:, 1, 3] = Ra          # iq
        A[:, 1, 4] = -1.0        # psi_d

        # (3) network x-axis: cosd*vd - sind*vq + (-Rline*cosd+Xline*sind)*id + (Rline*sind+Xline*cosd)*iq = v_inf_x
        A[:, 2, 0] = cosd
        A[:, 2, 1] = -sind
        A[:, 2, 2] = -Rline * cosd + Xline * sind
        A[:, 2, 3] =  Rline * sind + Xline * cosd

        # (4) network y-axis: sind*vd + cosd*vq + (-Rline*sind - Xline*cosd)*id + (-Rline*cosd + Xline*sind)*iq = v_inf_y
        A[:, 3, 0] =  sind
        A[:, 3, 1] =  cosd
        A[:, 3, 2] = -Rline * sind - Xline * cosd
        A[:, 3, 3] = -Rline * cosd + Xline * sind

        # (5) id = (gamma_d1*E'_q - psi_d + (1-gamma_d1)*psi''_d) / X''_d  ->  X''_d * id + psi_d = gamma_d1*E'_q + (1-gamma_d1)*psi''_d
        A[:, 4, 2] = X__d
        A[:, 4, 4] = 1.0

        # (6) iq = (-gamma_q1*E'_d - psi_q + (1-gamma_q1)*psi''_q) / X''_q ->  X''_q * iq + psi_q = -gamma_q1*E'_d + (1-gamma_q1)*psi''_q
        A[:, 5, 3] = X__q
        A[:, 5, 5] = 1.0

        # Build b: (B, 6)
        b = states.new_zeros((B, 6))
        b[:, 2] = vx_inf
        b[:, 3] = vy_inf
        b[:, 4] = gamma_d1 * E_q_dash + (1.0 - gamma_d1) * psi_d_pp
        b[:, 5] = -gamma_q1 * E_d_dash + (1.0 - gamma_q1) * psi_q_pp

        # Optional Tikhonov regularization
        eps = getattr(self, "solve_regularization", 0.0)
        if eps and eps > 0:
            I = torch.eye(6, device=device, dtype=dtype).unsqueeze(0)  # (1,6,6)
            A = A + eps * I

        # Solve A * y = b (batched)
        sol = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)  # (B, 6)

        # Extract currents
        id_ = sol[:, 2]
        iq_ = sol[:, 3]
        currents = torch.stack((id_, iq_), dim=-1)  # (B, 2) = [id, iq]
        return currents

        
    def pinn_train2(self, num_of_skip_data_points, num_of_skip_col_points, num_of_skip_val_points, wandb_run=None):
        """
        Train the model with all tensors on a consistent device/dtype, and ensure
        inputs used for time derivatives require gradients.
        """
        # ---------------------------------------------------------------------
        # 0) Single source of truth for device & dtype
        # ---------------------------------------------------------------------
        device = self.device
        dtype = getattr(self, "dtype", next(self.model.parameters()).dtype)

        def _to(x):  # convenience: move to device + cast dtype
            return x.to(device=device, dtype=dtype)

        # ---------------------------------------------------------------------
        # 1) Load and cast all data to the same dtype BEFORE creating DataLoaders
        # ---------------------------------------------------------------------
        (x_train, y_train,
         x_train_col, x_train_col_ic, y_train_col_ic,
         x_val, y_val) = self.data_loader.define_train_val_data2(
            self.cfg.dataset.perc_of_data_points,
            self.cfg.dataset.perc_of_col_points,
            num_of_skip_data_points,
            num_of_skip_col_points,
            num_of_skip_val_points
        )

        x_train, y_train             = _to(x_train), _to(y_train)
        x_train_col                  = _to(x_train_col)
        x_train_col_ic, y_train_col_ic = _to(x_train_col_ic), _to(y_train_col_ic)
        x_val, y_val                 = _to(x_val), _to(y_val)

        # DataLoaders now yield batches already in the correct dtype/device
        batch_size = (self.cfg.nn.batch_size if self.cfg.nn.batch_size != "None"
                      else max(len(x_train), len(x_train_col), len(x_train_col_ic)))

        train_loader        = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size)
        collocation_loader  = DataLoader(x_train_col, batch_size=batch_size)
        col_ic_loader       = DataLoader(TensorDataset(x_train_col_ic, y_train_col_ic), batch_size=batch_size)

        print("Number of labeled training data:", x_train.shape[0],
              "Number of collocation points:", x_train_col.shape[0],
              "Number of collocation points (IC):", x_train_col_ic.shape[0],
              "Number of validation data:", x_val.shape[0])

        folder_name = self.folder_name_f2(self.cfg)
        os.makedirs(os.path.join(self.cfg.dirs.model_dir, folder_name), exist_ok=True)
        self.wandb_run = wandb_run

        self.weighting_scheme = PINNWeighting(self.model, self.cfg, device, self.output_dim, self.wandb_run)

        print("getting in training")
        self.weight_currents = getattr(self.cfg.nn.weighting, "weight_currents", 0.121)
        print(f"current weights:{self.weight_currents}")
        weight_currents_t = torch.as_tensor(self.weight_currents, device=device, dtype=dtype)

        for epoch in range(self.cfg.nn.num_epochs):
            self.model.train()

            # optional loss schedule switch
            if epoch == 300 and not isinstance(self.criterion, nn.L1Loss):
                print(f">>> Switching loss from {type(self.criterion).__name__} to L1Loss at epoch {epoch+1}")
                self.criterion = nn.L1Loss()

            if self.cfg.nn.batch_size != "None":
                # ----------------------
                # Batched training path
                # ----------------------
                for (x_batch, y_batch), x_col_batch, (x_ic_batch, y_ic_batch) in zip(
                    train_loader, collocation_loader, col_ic_loader
                ):
                    # Tensors already correct dtype/device from DataLoader + prep above.
                    # Enable grads on the inputs where we'll need time derivatives.
                    x_batch.requires_grad_(True)
                    x_col_batch.requires_grad_(True)

                    # For IC batch we do not need input grads (no derivatives used).
                    x_ic_batch.requires_grad_(False)

                    def closure():
                        # ----- data point physics -----
                        output, dydt0, ode0 = self.calculate_point_grad2(x_batch, y_batch)
                        # ----- collocation physics -----
                        dydt1, ode1 = self.calculate_point_grad2(x_col_batch, None)
                        # ----- initial condition (t=0) -----
                        output_col0 = self.forward_pass(x_ic_batch)

                        # Data loss
                        loss_data = self.criterion(output, y_batch)

                        # Currents mismatch (typed to the same dtype)
                        with torch.no_grad():
                            currents_truth = self.currents_from_states(y_batch)   # (B,2) same dtype/device as y_batch
                        currents_pred   = self.currents_from_states(output)      # (B,2)
                        loss_currents   = self.criterion(currents_pred, currents_truth)

                        # Physics losses
                        loss_dt = [self.criterion(dydt0[:, i], ode0[:, i]) for i in range(dydt0.shape[1])]
                        mean_loss_dt = torch.mean(torch.stack(loss_dt))

                        # (If you want the time-factored variant, keep your helper call; here we keep your original per-dim logic.)
                        loss_pinn = [self.criterion(dydt1[:, i], ode1[:, i]) for i in range(dydt1.shape[1])]
                        mean_loss_pinn = torch.mean(torch.stack(loss_pinn))

                        loss_pinn_ic = self.criterion(output_col0, y_ic_batch)

                        # Combine with your weighting scheme (dtype-consistent)
                        loss_total, self.losses = self.weighting_scheme.compute_weighted_loss(
                            loss_data, loss_dt, loss_pinn, loss_pinn_ic, epoch
                        )
                        # Add currents term with its (typed) weight
                        loss_total = loss_total + weight_currents_t * loss_currents

                        # Stash for logging/printing
                        #self.loss_total  = loss_total
                        #self.loss_data   = loss_data
                        #self.loss_dt     = mean_loss_dt
                        #self.loss_pinn   = mean_loss_pinn
                        #self.loss_pinn_ic= loss_pinn_ic
                        #self.loss_currents = loss_currents
                        
                        self.loss_total_scalar    = float(loss_total.detach())
                        self.loss_data_scalar     = float(loss_data.detach())
                        self.loss_dt_scalar       = float(mean_loss_dt.detach())
                        self.loss_pinn_scalar     = float(mean_loss_pinn.detach())
                        self.loss_pinn_ic_scalar  = float(loss_pinn_ic.detach())
                        self.loss_currents_scalar = float(loss_currents.detach())

                        self.weighting_scheme.log_losses(
                            [loss_total, loss_data, mean_loss_dt, mean_loss_pinn, loss_pinn_ic, loss_currents],
                            epoch, ["total_loss","data","dt","pinn","pinn_ic","currents"]
                        )

                        self.optimizer.zero_grad(set_to_none=True)
                        loss_total.backward()
                        return loss_total

                    try:
                        # LBFGS-style
                        self.optimizer.step(closure)
                    except TypeError:
                        # Adam/SOAP-style
                        _ = closure()          # does zero_grad(), backward()
                        self.optimizer.step()

                    # After the LBFGS step, it's fine to clear the grad flags (new batches will set them again).
                    x_batch.requires_grad_(False)
                    x_col_batch.requires_grad_(False)
                    

            else:
                # ----------------------
                # Full-batch training path
                # ----------------------
                # Enable grads on inputs used for time derivatives
                x_train.requires_grad_(True)
                x_train_col.requires_grad_(True)
                x_train_col_ic.requires_grad_(False)

                def closure():
                    output, dydt0, ode0 = self.calculate_point_grad2(x_train, y_train)
                    dydt1, ode1         = self.calculate_point_grad2(x_train_col, None)
                    output_col0         = self.forward_pass(x_train_col_ic)

                    loss_data = self.criterion(output, y_train)

                    with torch.no_grad():
                        currents_truth = self.currents_from_states(y_train)
                    currents_pred   = self.currents_from_states(output)
                    loss_currents   = self.criterion(currents_pred, currents_truth)

                    loss_dt = [self.criterion(dydt0[:, i], ode0[:, i]) for i in range(dydt0.shape[1])]
                    mean_loss_dt = torch.mean(torch.stack(loss_dt))

                    loss_pinn = [self.criterion(dydt1[:, i], ode1[:, i]) for i in range(dydt1.shape[1])]
                    mean_loss_pinn = torch.mean(torch.stack(loss_pinn))

                    loss_pinn_ic = self.criterion(output_col0, y_train_col_ic)

                    loss_total, self.losses = self.weighting_scheme.compute_weighted_loss(
                        loss_data, loss_dt, loss_pinn, loss_pinn_ic, epoch
                    )
                    loss_total = loss_total + weight_currents_t * loss_currents

                    #self.loss_total   = loss_total
                    #self.loss_data    = loss_data
                    #self.loss_dt      = mean_loss_dt
                    #self.loss_pinn    = mean_loss_pinn
                    #self.loss_pinn_ic = loss_pinn_ic
                    #self.loss_currents= loss_currents
                    
                    self.loss_total_scalar    = float(loss_total.detach())
                    self.loss_data_scalar     = float(loss_data.detach())
                    self.loss_dt_scalar       = float(mean_loss_dt.detach())
                    self.loss_pinn_scalar     = float(mean_loss_pinn.detach())
                    self.loss_pinn_ic_scalar  = float(loss_pinn_ic.detach())
                    self.loss_currents_scalar = float(loss_currents.detach())

                    self.weighting_scheme.log_losses(
                        [loss_total, loss_data, mean_loss_dt, mean_loss_pinn, loss_pinn_ic, loss_currents],
                        epoch, ["total_loss","data","dt","pinn","pinn_ic","currents"]
                    )

                    self.optimizer.zero_grad(set_to_none=True)
                    loss_total.backward()
                    return loss_total

                try:
                    # LBFGS-style
                    self.optimizer.step(closure)
                except TypeError:
                    # Adam/SOAP-style
                    _ = closure()          # does zero_grad(), backward()
                    self.optimizer.step()

                # Optional: turn off requires_grad on the big holders after the step
                x_train.requires_grad_(False)
                x_train_col.requires_grad_(False)

            # -----------------------------------------------------------------
            # Validation (consistent dtype + enable grads only for validation d/dt)
            # -----------------------------------------------------------------
            self.model.eval()

            x_val_req = x_val.detach().clone().requires_grad_(True)
            with torch.no_grad():
                # We need gradients of outputs w.r.t. time; calculate_point_grad2 will
                # create the necessary graph from x_val_req (requires_grad=True).
                pass

            val_outputs, val_dydt0, val_ode0 = self.calculate_point_grad2(x_val_req, y_val)

            loss_val_data = self.criterion(val_outputs, y_val)
            loss_val_physics = [self.criterion(val_dydt0[:, i], val_ode0[:, i]) for i in range(val_dydt0.shape[1])]
            mean_loss_val_physics = torch.mean(torch.stack(loss_val_physics))

            val_loss     = loss_val_data.item()
            val_dt_loss  = mean_loss_val_physics.item()

            with torch.no_grad():
                val_currents_truth = self.currents_from_states(y_val)
                val_currents_pred  = self.currents_from_states(val_outputs)
                val_loss_currents  = self.criterion(val_currents_pred, val_currents_truth).item()

            # Periodic weight update/logging
            if (epoch + 1) % self.cfg.nn.weighting.update_weights_freq == 0:
                if self.cfg.nn.weighting.update_weight_method == "Sam":
                    self.weighting_scheme.update_weights(self.losses, epoch)
                if wandb_run is not None:
                    self.log_plot(val_outputs, y_val, epoch, wandb_run, x_val)

            if (epoch + 1) % 50 == 0:
                #print(f'Epoch [{epoch+1}/{self.cfg.nn.num_epochs}], '
                #      f'Loss: {self.loss_total.item():.4f}, '
                #      f'Loss_data: {self.loss_data.item():.4f}, '
                #      f'Loss_dt: {self.loss_dt.item():.4f}, '
                #      f'Loss_pinn: {self.loss_pinn.item():.4f}, '
                #      f'loss_currents:{self.loss_currents.item():.4f} , '
                #      f'Loss_pinn_ic : {self.loss_pinn_ic.item():.4f}',
                #      val_loss, val_dt_loss)
                      
                print(f'Epoch [{epoch+1}/{self.cfg.nn.num_epochs}], '
                      f'Loss: {self.loss_total_scalar:.4f}, '
                      f'Loss_data: {self.loss_data_scalar:.4f}, '
                      f'Loss_dt: {self.loss_dt_scalar:.4f}, '
                      f'Loss_pinn: {self.loss_pinn_scalar:.4f}, '
                      f'loss_currents: {self.loss_currents_scalar:.4f} , '
                      f'Loss_pinn_ic: {self.loss_pinn_ic_scalar:.4f}',
                      val_loss, val_dt_loss)

            # Save & log periodically
            save_iteration = 500 if self.cfg.nn.optimizer == "LBFGS" else 10000
            if (epoch + 1) % save_iteration == 0:
                name = (f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_"
                        f"{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_"
                        f"{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_"
                        f"{self.cfg.dataset.transform_output}_{self.weight_data}_{self.weight_dt}_"
                        f"{self.weight_pinn}_{self.weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}.pth")
                self.save_model(os.path.join(folder_name, name))

                if wandb_run is not None:
                    log_data = {
                        "Val_loss": val_loss,
                        "Val_dt_loss": val_dt_loss,
                        "Val_loss_currents": val_loss_currents,
                        #"Loss": self.loss_total.item(),
                        #"Loss_data": self.loss_data.item(),
                        #"Loss_dt": self.loss_dt,
                        #"Loss_pinn": self.loss_pinn,
                        #"Loss_pinn_ic": self.loss_pinn_ic,
                        "Loss": self.loss_total_scalar,
                        "Loss_data": self.loss_data_scalar,
                        "Loss_dt": self.loss_dt_scalar,
                        "Loss_pinn": self.loss_pinn_scalar,
                        "Loss_pinn_ic": self.loss_pinn_ic_scalar,
                        "Weight_data": self.weight_data,
                        "Weight_dt": self.weight_dt,
                        "Weight_pinn": self.weight_pinn,
                        "Weight_pinn_ic": self.weight_pinn_ic,
                        "Weight_currents": float(self.weight_currents),
                        "epoch": epoch
                    }
                    wandb_run.log(log_data)

            # Early stopping
            if self.cfg.nn.early_stopping:
                self.early_stopping(val_loss, self.model)
                if self.early_stopping.early_stop:
                    print("Early stopping")
                    self.early_stopping.save_checkpoint(val_loss, self.model)
                    break

        # Final save if needed
        if self.early_stopping.early_stop == True or (epoch + 1) % save_iteration != 0:
            name = (f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_"
                    f"{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_"
                    f"{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_"
                    f"{self.cfg.dataset.transform_output}_{self.weight_data}_{self.weight_dt}_"
                    f"{self.weight_pinn}_{self.weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}.pth")
            self.save_model(os.path.join(folder_name, name))

        self.final_name = os.path.join(
            folder_name,
            f"{self.cfg.model.model_flag}{self.cfg.nn.type}_{self.cfg.time}_{epoch+1}_"
            f"{self.data_loader.training_shape}_{self.data_loader.training_col_shape}_"
            f"{self.data_loader.validation_shape}_{self.cfg.dataset.transform_input}_"
            f"{self.cfg.dataset.transform_output}_{self.weight_data}_{self.weight_dt}_"
            f"{self.weight_pinn}_{self.weight_pinn_ic}_{self.cfg.nn.weighting.update_weight_method}"
        )

        total_test_loss = self.test_model(0, 500, wandb_run)
        return

    
    
    def test_model(self, starting_traj=0, total_traj=1, run=None):
        """
        This function tests the neural network model

        Args:
            x_train (torch.Tensor): input data
            y_train (torch.Tensor): output data
            num_epochs (int): number of epochs
        """
        total_traj = total_traj if total_traj < self.data_loader.total_test_trajectories else self.data_loader.total_test_trajectories
        sample_per_traj = int(self.data_loader.sample_per_traj)

        x_test,y_test = self.data_loader.define_test_data(starting_traj,sample_per_traj,total_traj)
        x_test = x_test.to(self.device, dtype=self.dtype)
        y_test = y_test.to(self.device, dtype=self.dtype)

        self.model.eval()
        with torch.no_grad():
            y_pred = self.forward_pass(x_test)
            test_loss = self.criterion(y_pred, y_test)
            test_loss_mae = self.criterion_mae(y_pred, y_test)
        print("Total test trajectories",total_traj)
        print(f'Loss: {test_loss.item():.8f}')
        print(f'MAE Loss: {test_loss_mae.item():.8f}')
        total_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('Total trainable parameters',total_trainable_params)
        if run is not None:
            run.log({"Test_loss": test_loss.item() })
            run.log({"MAE Test loss": test_loss_mae.item() })
            self.log_plot(y_pred, y_test, None, run,x_test)
        mae, rmse = self.loss_over_time(x_test, y_test, y_pred, run)
        return test_loss.item()

    def log_plot(self, output, target, epoch, run,x_test):
        #log in wandb
        starting_traj = 0
        total_traj = 5
        num_per_traj = int(self.data_loader.sample_per_traj)
        down_limit = starting_traj*num_per_traj
        upper_limit = (starting_traj+total_traj)*num_per_traj
        var_name = ["theta","omega(r/s)","E_q(pu)","E_d(pu)"]
        modeling_guide_path = os.path.join(self.cfg.dirs.init_conditions_dir, "modellings_guide.yaml")
        modeling_guide = OmegaConf.load(modeling_guide_path)
        #check if proposed modeling is in the modeling guide
        for model in modeling_guide:
            model_name = model.get("name")
            if model_name == self.cfg.model.model_flag:
                self.keys = model.get("keys")

        for var in range(len(self.keys)):
            plt.figure()
            plt.title(f"Trajectories {starting_traj} to {starting_traj+total_traj} for variable {self.keys[var]}")
            # plot with x axis x_test[:,0]
            plt.plot(x_test[down_limit:upper_limit,0].detach().cpu().numpy(), output[down_limit:upper_limit,var].detach().cpu().numpy(), label="Predicted")
            plt.plot(x_test[down_limit:upper_limit,0].detach().cpu().numpy(), target[down_limit:upper_limit,var].detach().cpu().numpy(), label="True")
            plt.xlabel("Time(s)")
            plt.legend()
            image = wandb.Image(plt)
            if epoch is None:
                run.log({f"Test output {var}": image})
            else:
                run.log({f"Output {var}": image, 'epoch': epoch})
            plt.close()
        return
    
    def loss_over_time(self, x_test, y_test, y_pred, run = None):

        unique_values = torch.unique(x_test[:,0]) # get the unique values of the time
        mae = []
        rmse = []
        for value in unique_values: # for each time step
            index = torch.where(x_test[:,0] == value) # find the indexes of the time step
            # calculate the mae and rmse for each value
            y_pred_ = y_pred[index] # keep only the points at the specific time
            y_true = y_test[index] # keep only the points at the specific time
            mae_var = []
            rmse_var = []
            for i in range(y_pred_.shape[1]):
                mae_var.append(self.criterion_mae(y_pred_[:,i], y_true[:,i]).item()) # calculate the mae for each variable
                rmse_var.append(self.criterion(y_pred_[:,i], y_true[:,i]).item()) # calculate the rmse for each variable
            mae.append((mae_var))
            rmse.append((rmse_var))
        mae = np.array(mae)
        rmse = np.array(rmse)
        mae2 = torch.abs(y_test - y_pred)  # Calculate absolute errors for each prediction
        var_name = ["theta","omega(r/s)","E_q(pu)","E_d(pu)"]
        if run is not None:
            for i in range(y_pred_.shape[1]):
                """
                plt.figure()
                plt.title(f"MAE for variable {var_name[i]} over time")
                """
                mean_mae = np.mean(mae[:,i])
                """
                plt.plot(unique_values.detach().cpu().numpy(), mae[:,i], label=f"Mean MAE: {mean_mae}")
                plt.xlabel("Time(s)")
                plt.ylabel("MAE")
                plt.legend()
                run.log({f"MAE for variable {var_name[i]} over time": wandb.Image(plt)})
                plt.close()
                plt.figure()
                plt.title(f"RMSE for variable {var_name[i]} over time")
                """
                mean_rmse = np.mean(rmse[:,i])
                """
                plt.plot(unique_values.detach().cpu().numpy(), rmse[:,i], label=f"Mean RMSE: {mean_rmse}")
                plt.xlabel("Time(s)")
                plt.ylabel("RMSE")
                plt.legend()
                run.log({f"RMSE for variable {var_name[i]} over time": wandb.Image(plt)})
                plt.close()
                """
                max_mae = torch.max(mae2[:,i])  # Find the maximum absolute error # calculate the absolute error for each prediction, to find max mae

                #log only mean values
                run.log({f"Mean MAE for variable {self.keys[i]}": mean_mae})
                run.log({f"Mean RMSE for variable {self.keys[i]}": mean_rmse})
                run.log({f"Max MAE for variable {self.keys[i]}": max_mae.item()})
            time = unique_values.detach().cpu().numpy()
            for i in range(y_pred_.shape[1]):
                for j in range(time.shape[0]):
                    #run.log({"Maw ": loss_total.item(), 'epoch': epoch})
                    # log MAE and RMSE for each variable at time  
                
                    run.log({f"MAE for variable {self.keys[i]}": mae[j,i], "Time": time[j]})
                    run.log({f"RMSE for variable {self.keys[i]}": rmse[j,i], "Time": time[j]})

        max_mae = torch.max(mae2)  # Find the maximum absolute error
        run.log({"Test Max AE": max_mae.item()})
        #save the mae and rmse
        full_path = os.path.join(self.cfg.dirs.model_dir, self.final_name)
        np.save(full_path+"_mae.npy", mae)
        np.save(full_path+"_rmse.npy", rmse)

        return mae, rmse

    def save_model(self,name):
        """
        Save model weights to the model_dir.      

        Args:
            name (str): name of the model 
        """
        #save model to the model_dir
        model_dir = self.cfg.dirs.model_dir
        #find if there is such folder in the model_dir
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)

        model_path = os.path.join(model_dir,name)
        

        model_data = {"model_state_dict":self.model.state_dict()}
        if self.cfg.dataset.transform_input != "None":
            #extend the model_data dict
            model_data["minus_input"] = self.data_loader.minus_input
            model_data["divide_input"] = self.data_loader.divide_input

        if self.cfg.dataset.transform_output != "None":
            model_data["minus_target"] = self.data_loader.minus_target
            model_data["divide_target"] = self.data_loader.divide_target
    
        torch.save(model_data, model_path)
        
        print("Model( and tf values) saved:", model_path)
        return
    
    def load_model(self,name=None):
        """
        Load neural network model weights from the model_dir.

        Args:
            name (str): name of the model
        """
        #load model from the model_dir
        model_dir = self.cfg.dirs.model_dir
        if not os.path.exists(model_dir) or len(os.listdir(model_dir))==0:
            raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")
        if name is None:
            #find first model in the model_dir
            name=os.listdir(model_dir)[0]
            if name=='.gitkeep':
                if len(os.listdir(model_dir))==1:
                    raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")
                name=os.listdir(model_dir)[1]
            print("load model:",name)
        
        model_path = os.path.join(model_dir, name)
        if not os.path.exists(model_path):
            print(os.path.join(model_dir,name))
            raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")

        model_data = torch.load(model_path)
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.to(self.device, dtype=self.dtype)     # <- ensure float64 now
        return None


    def load_model_2(self, name=None):
        """
        Load neural network model weights from the model_dir.
    
        Args:
            name (str | None): checkpoint filename or relative path. If None,
                               the first model inside 'data_dt_pinn_ic' is used,
                               otherwise falls back to the first entry in model_dir.
        """
        model_dir = self.cfg.dirs.model_dir
        preferred_subdir = "data_dt_pinn_ic"
    
        if not os.path.isdir(model_dir) or len(os.listdir(model_dir)) == 0:
            raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")
    
        model_path = None
    
        if name is None:
            # 1) Prefer the first model *inside* ./data_dt_pinn_ic (search recursively)
            preferred_dir = os.path.join(model_dir, preferred_subdir)
            if os.path.isdir(preferred_dir):
                # Look for common checkpoint extensions first
                patterns = ("*.pth", "*.pt", "*.ckpt", "*.bin", "*.tar")
                candidates = []
                for pat in patterns:
                    candidates.extend(glob.glob(os.path.join(preferred_dir, "**", pat), recursive=True))
    
                # If none found by extension, fall back to the first file we can find
                if not candidates:
                    for root, _, files in os.walk(preferred_dir):
                        files = [f for f in sorted(files) if f != ".gitkeep"]
                        if files:
                            candidates = [os.path.join(root, files[0])]
                            break
    
                if candidates:
                    candidates.sort()
                    model_path = candidates[0]
    
            # 2) If the preferred subdir didn't yield anything, fall back to original logic
            if model_path is None:
                entries = [e for e in sorted(os.listdir(model_dir)) if e != ".gitkeep"]
                if not entries:
                    raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")
                name = entries[0]
                model_path = os.path.join(model_dir, name)
    
            print("load model:", os.path.relpath(model_path, model_dir))
    
        else:
            # Respect explicit name; allow either relative to model_dir or to the preferred subdir
            direct_candidate = os.path.join(model_dir, name)
            subdir_candidate = os.path.join(model_dir, preferred_subdir, name)
    
            if os.path.exists(direct_candidate):
                model_path = direct_candidate
            elif os.path.exists(subdir_candidate):
                model_path = subdir_candidate
            else:
                # As a convenience, also allow recursive match inside the preferred subdir
                matches = glob.glob(os.path.join(model_dir, preferred_subdir, "**", name), recursive=True)
                if matches:
                    model_path = sorted(matches)[0]
    
            if model_path is None or not os.path.exists(model_path):
                raise Exception("No model found in the model_dir, please correct path and name of the model from the bucket first")
    
            print("load model:", os.path.relpath(model_path, model_dir))
    
        model_data = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(model_data["model_state_dict"])
        self.model.to(self.device, dtype=self.dtype)     # <- ensure float64 now
        return None


    
    def plot(self, x_train, y_train, var=0):
        """
        This function plots the data

        Args:
            x_train (torch.Tensor): input data
            y_train (torch.Tensor): output data
            var (int): variable to plot
        """
        y_pred = self.test(x_train)
        x_train = x_train[:,0].cpu().detach().numpy() # x is the time
        y_train = y_train[:,var].cpu().detach().numpy() 
        y_pred = y_pred[:,var].cpu().detach().numpy()
        plt.figure()
        plt.plot(x_train, y_train, 'ro', label='Original data')
        plt.plot(x_train, y_pred, 'kx-', label='Fitted line')
        plt.show()
        return
    
    def plot_all(self, x_train, y_train):
        """
        This function plots all the data in pairs

        Args:
            x_train (torch.Tensor): input data
            y_train (torch.Tensor): output data
        """
        y_pred = self.test(x_train)
        x_train = x_train[:,0].cpu().detach().numpy()
        y_train = y_train.cpu().detach().numpy()
        y_pred = y_pred.cpu().detach().numpy()
        plt.figure(figsize=(10, 5))  # Create a figure with a specific size
        for i in range(y_train.shape[1]):
            plt.subplot(1, 2, i % 2 + 1)  # Create subplots, alternating between two columns
            plt.plot(x_train, y_train[:, i], 'ro', label='Original data')
            plt.plot(x_train, y_pred[:, i], 'kx-', label='Fitted line')
            plt.legend()
            if i % 2 != 0:
                plt.show()  # Show the plot after every two iterations
        return
    
    def plot_all_dt(self, x_train, y_train):
        """
        This function plots the derivative of all the data in pairs
        """
        y_pred = self.test(x_train) # Predict the output data
        x_train = x_train[:,0].cpu().detach().numpy() # Keep only the time column
        dt = self.calculate_from_ode(y_train)  # Calculate the derivative of the output data
        dt_pred = self.calculate_from_ode(y_pred) # Calculate the derivative of the predicted output data
        dt = dt.cpu().detach().numpy()
        dt_pred = dt_pred.cpu().detach().numpy()
        plt.figure(figsize=(10, 5))
        for i in range(y_train.shape[1]):
            plt.subplot(1, 2, i % 2 + 1)
            plt.plot(x_train, dt[:, i], 'ro', label='Original data')
            plt.plot(x_train, dt_pred[:, i], 'kx-', label='Fitted line')
            plt.legend()
            if i % 2 != 0:
                plt.show()
        return
