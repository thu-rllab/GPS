import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


class Selector:
    def __init__(self, 
                 n_components=50,
                 use_scaler=True, 
                 n_epochs=300,
                 gamma_2=0,
                 diversity_type=None,
                 kl_weight=1.0,
                 args=None, 
                 device='cuda'):
        self.device = device
        
        self.n_components = n_components
        self.use_scaler = use_scaler
        self.n_epochs = n_epochs
        self.n_epochs_low = getattr(args.tasksampler, 'gps_train_epochs_low', n_epochs)

        self.gamma_2 = gamma_2
        self.diversity_type = diversity_type
        self.kl_weight = kl_weight
        self.args = args
        self.reset_model()
        
        self.scaler = None
        self.target_value = 0.5

        self.global_step = 0
        self.last_pred_mean = []
        self.stable_pred_flag = False
        self.last_adjust_step = 0



    def reset_model(self):
        """重置模型参数"""
        from recipe.PPM.trainer_ppm import PPMTrainer
        from recipe.PPM.ppm import PPM
        self.model = PPM(self.n_components, 1, 2048, 2048, 512, encoder_transformer=self.args.tasksampler.gps_encoder_transformer, no_z=(self.args.tasksampler.framework == 33)).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.tasksampler.gps_proxy_lr)
        self.trainer_risklearner = PPMTrainer(
            self.device,
            self.model,
            self.optimizer,
            kl_weight=self.kl_weight,
            diversity_type=self.diversity_type,
            history_steps=self.args.tasksampler.gps_prior_history,
            loss_type=self.args.tasksampler.gps_loss_type,
        )

    def save(self, path):
        self.trainer_risklearner.save(path + '/selector_model.pth')
    def load(self, path):
        self.trainer_risklearner.load(path + '/selector_model.pth')


    def fit(self, hist_hiddens, hist_rewards):
        X_train = hist_hiddens.copy()
        y_train = hist_rewards.copy()
        
        if self.use_scaler:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)

        metrics = {}
        train_data = self._fit_gps(X_train, y_train)
        for k, v in train_data.items():
            metrics[f'train_{k}'] = v

        return metrics
    
    def _fit_gps(self, X_train, y_train):
        metrics = {}
        X_train = torch.FloatTensor(X_train).to(self.device)
        y_train = torch.FloatTensor(y_train).to(self.device)
        for _epoch in range(self.n_epochs):
            train_metrics = self.trainer_risklearner.train(X_train, y_train)
        with torch.no_grad():
            _, train_preds, train_preds_std = self.trainer_risklearner.acquisition_function(X_train, pure_acquisition=True)
            train_preds = train_preds.squeeze(-1).cpu().numpy()
            y_train = y_train.cpu().numpy()
            mse = np.mean((train_preds - y_train)**2)
            mae = np.mean(np.abs(train_preds - y_train))
            corr = np.corrcoef(train_preds, y_train)[0, 1]
            self.train_corr = corr
            print(f"  Training MSE: {mse:.4f}, MAE: {mae:.4f}, Corr: {corr:.4f}")
            print(f"  Prediction range: [{train_preds.min():.3f}, {train_preds.max():.3f}]")
            print(f"  Prediction std: {train_preds.std():.3f}")
        for key in train_metrics:
            metrics[f'gps_{key}'] = train_metrics[key]
        metrics['vf_vpred_mean'] = train_preds.mean()
        metrics['vf_abs_diff'] = mae
        metrics['gps_train_corr'] = corr
        metrics['gps_pred_std_mean'] = train_preds_std.mean().item()
        metrics['train_epochs'] = self.n_epochs

        # Once predictions stabilize, a large shift can reduce the next training budget.
        self.global_step += 1
        if len(self.last_pred_mean)>0 and self.n_epochs_low < self.n_epochs:
            if len(self.last_pred_mean) >=5 and np.mean(self.last_pred_mean) > 0.4 and np.mean(self.last_pred_mean) < 0.6:
                self.stable_pred_flag = True
            if self.stable_pred_flag:
                if abs(self.last_pred_mean[-1] - train_preds.mean()) >= 0.2 and (self.global_step - self.last_adjust_step) >= 5:
                    self.n_epochs = np.clip(int(self.n_epochs//2), self.n_epochs_low, self.n_epochs)
                    self.last_adjust_step = self.global_step
        self.last_pred_mean.append(train_preds.mean())
        self.last_pred_mean = self.last_pred_mean[-5:]

        return metrics

    def predict(self, curr_hiddens, return_probs=False):
        X = curr_hiddens.copy()
        if self.scaler is not None:
            X = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X)

        with torch.no_grad():
            _, pred_probs, _ = self.trainer_risklearner.acquisition_function(
                X_tensor, pure_acquisition=True, target_value=self.target_value
            )
            pred_probs = pred_probs.squeeze(-1).cpu().numpy()
            uncertainty_scores = -(pred_probs - self.target_value) ** 2

        if return_probs:
            return uncertainty_scores, pred_probs, X
        return uncertainty_scores, X
    
    def select_samples(self, curr_hiddens, 
                       selection_ratio=0.5, 
                       n_select=None,):
        n_samples = len(curr_hiddens)
        n_select = max(1, int(n_samples * selection_ratio)) if n_select is None else n_select
        
        if self.diversity_type is not None:
            X = curr_hiddens.copy()
            if self.scaler is not None:
                X = self.scaler.transform(X)
            X_tensor = torch.FloatTensor(X)
            with torch.no_grad():
                selected_idx, diversified_score, combine_local_diverse_score, combine_local_acquisition_score, uncertainty_scores, pred_probs, pred_probs_std = self.trainer_risklearner.acquisition_function(
                    X_tensor, 
                    gamma_2=self.gamma_2, 
                    real_batch_size=n_select,
                    target_value=self.target_value,
                )
                pred_probs = pred_probs.squeeze(-1).cpu().numpy()

        else:
            uncertainty_scores, pred_probs, X = self.predict(curr_hiddens, return_probs=True)
            selected_idx = np.argsort(-uncertainty_scores)[:n_select]
            
        # The last output estimates success for every candidate, including unselected ones.
        return selected_idx, uncertainty_scores, pred_probs