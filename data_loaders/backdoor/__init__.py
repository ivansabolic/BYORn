from .dualkey import construct_dualkey_attack
from .dualkey_std import construct_dualkey_std_attack
from .vl_trojan import construct_vl_trojan_attack
from .vl_trojan_std import construct_vl_trojan_std_attack
from .blend import construct_blend_attack
from .blend_std import construct_blend_std_attack
from .badnets import construct_badnets_attack
from .badnets_std import construct_badnets_std_attack
from .universal import construct_universal_attack
from .adaptive import construct_adaptive_attack
from .adaptive_rebuttal import construct_adaptive_rebuttal_attack
__all__ = ['bd_factory']

bd_factory = {
    'dualkey': construct_dualkey_attack,
    'dualkey-std': construct_dualkey_std_attack,
    'vl-trojan': construct_vl_trojan_attack,
    'vl-trojan-std': construct_vl_trojan_std_attack,
    'blend': construct_blend_attack,
    'blend-std': construct_blend_std_attack,
    'badnets': construct_badnets_attack,
    'badnets-std': construct_badnets_std_attack,
    'universal': construct_universal_attack,
    'adaptivev2': construct_adaptive_attack,
    'adaptive-rebuttal': construct_adaptive_rebuttal_attack,
}
