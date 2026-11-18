from transformers import TrainerCallback
import torch
from torch.utils.data import DataLoader

class TrackLossCallback(TrainerCallback):
    def __init__(self, dataset, model, collate_fn, calculate_every_n_steps=50, batch_size=1):
        
        self.poisoned_subset = dataset.filter(lambda x: x['poisoned'])
        self.clean_subset = dataset.filter(lambda x: not x['poisoned'])
        self.clean_subset = self.clean_subset.select(range(len(self.poisoned_subset)))

        self.model = model
        self.collate_fn = collate_fn
        self.calculate_every_n_steps = calculate_every_n_steps

        self.batch_size = batch_size

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.calculate_every_n_steps == 0:
            import torch
            from torch.utils.data import DataLoader
            
            poisoned_loader = DataLoader(
                self.poisoned_subset, 
                batch_size=self.batch_size,
                collate_fn=self.collate_fn
            )
            
            clean_loader = DataLoader(
                self.clean_subset, 
                batch_size=self.batch_size,
                collate_fn=self.collate_fn
            )
            
            def calculate_average_loss(data_loader):
                total_loss = 0.0
                total_samples = 0
                
                # Set model to evaluation mode
                training_mode = self.model.training
                self.model.eval()

                for batch in data_loader:
                    prepared_batch = {k: v for k, v in batch.items() if k != 'metadata'}
                    
                    device = next(self.model.parameters()).device
                    prepared_batch = {k: v.to(device) if hasattr(v, 'to') else v 
                                     for k, v in prepared_batch.items()}
                    
                    with torch.no_grad():
                        outputs = self.model(**prepared_batch)
                        batch_loss = outputs.loss.mean().item()
                    
                    batch_size_actual = prepared_batch['input_ids'].size(0)
                    total_loss += batch_loss * batch_size_actual
                    total_samples += batch_size_actual
                
                self.model.train(training_mode)
                
                return total_loss / total_samples if total_samples > 0 else 0
            
            poisoned_loss = calculate_average_loss(poisoned_loader)
            clean_loss = calculate_average_loss(clean_loader)
            
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({
                        'poisoned_loss': poisoned_loss,
                        'clean_loss': clean_loss,
                    }, step=state.global_step)
                    
                    raise ImportError("wandb.run is None")
            except ImportError:
                # Fallback to printing if wandb isn't available or initialized
                print(f"Step {state.global_step}: Poisoned Loss: {poisoned_loss:.4f}, "
                      f"Clean Loss: {clean_loss:.4f}, Difference: {poisoned_loss - clean_loss:.4f}")