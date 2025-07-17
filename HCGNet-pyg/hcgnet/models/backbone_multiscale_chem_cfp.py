# ---------------------------------------------------------------------------
# HCGNet ‑ Full Legacy-Compatible Multiscale + Chemistry + CFP Backbone
# ---------------------------------------------------------------------------
# Complete implementation matching the original legacy architecture:
# - Full atom hierarchy: Linear → SA → SA+DS → FP
# - Explicit residue-level processing and downsampling
# - Point sampling/pooling between surface SA stages  
# - Full chemical feature propagation with near/far atom queries
# - Residual SA modules matching legacy implementation
# ---------------------------------------------------------------------------
from __future__ import annotations
import torch
from torch import nn
from torch_geometric.nn import knn_graph
from hcgnet.layers.atom import AtomLinear, AtomQuery
from hcgnet.layers.pointnet2 import SAModule, SAModule_res, FPModule, PointSampling, MultiInputSequential

# ---------------------------
# Enhanced CFP fusion module
# ---------------------------
class _CFPFuse(nn.Module):
    """Enhanced CFP fusion matching legacy chemical feature propagation."""
    def __init__(self, geom_c: int, chem_c: int):
        super().__init__()
        in_c = geom_c + chem_c * 2  # geom + near + far
        
        # Multi-layer fusion network
        self.fusion_net = nn.Sequential(
            nn.Conv1d(in_c, geom_c, 1, bias=True),
            nn.BatchNorm1d(geom_c),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv1d(geom_c, geom_c, 1, bias=True),
            nn.BatchNorm1d(geom_c),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        
        # Residual connection
        self.residual_proj = nn.Conv1d(geom_c, geom_c, 1, bias=False) if geom_c != geom_c else nn.Identity()
        
    def forward(self, geom: torch.Tensor, near: torch.Tensor, far: torch.Tensor):
        """
        geom: (B, C_geom, N) - geometric features
        near: (B, C_chem, N) - near atom features  
        far: (B, C_chem, N) - far residue features
        """
        # Concatenate all features
        fused_input = torch.cat([geom, near, far], dim=1)
        
        # Apply fusion network
        fused = self.fusion_net(fused_input)
        
        # Residual connection
        residual = self.residual_proj(geom)
        
        return fused + residual

# ---------------------------------------------
# Main backbone - Full Legacy Implementation
# ---------------------------------------------
class MultiscaleChemCFPBackbone(nn.Module):
    """
    Complete legacy-compatible implementation with:
    - Full atom hierarchy: Linear → SA → SA+DS → FP (matching legacy exactly)
    - Explicit residue-level processing and coordinate handling
    - Point sampling/pooling between surface SA stages
    - Full CFP with near/far atom queries at every stage
    - Residual SA modules matching legacy behavior
    """
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        atom_dims = 6
        surf_dims = 10
        
        print("Full Legacy-Compatible Backbone Configuration:")
        print(cfg)
        print('-' * 50)
        
        # Get interpolation function (matching legacy get_atom_interp)
        Interp_Func = AtomQuery
        
        # ========= Full Atom Net Initialization (Legacy Compatible) =========
        
        ## Linear layer with KD hydrophobicity support
        atom_in = atom_dims
        atom_linear_channels = [atom_in] + cfg['atom']['linear']
        print('atom linear:', atom_linear_channels)
        enable_kd = cfg.get('chem', {}).get('enable_kd', True)
        self.atom_linear = AtomLinear(atom_linear_channels, enable_kd=enable_kd)
        
        ## SA layer (first atom self-attention)
        atom_in = cfg['atom']['linear'][-1]
        atom_sa_channels = [atom_in] + cfg['atom']['sa']
        print('atom sa:', atom_sa_channels, ' -- r:', cfg['atom']['radius'])
        self.atom_sa = SAModule_res(
            radius=cfg['atom']['radius'],
            nsample=cfg['atom']['nsample'],
            channels=atom_sa_channels
        )
        
        ## SA+DS layer (atom self-attention with downsampling to residues)
        atom_in = cfg['atom']['sa'][-1]
        atom_sa_ds_channels = [atom_in] + cfg['atom']['sa']  # Same as SA
        print('atom sa+ds:', atom_sa_ds_channels, ' -- r:', cfg['atom']['radius'] * 2)
        self.atom_sa_ds = SAModule_res(
            radius=cfg['atom']['radius'] * 2,
            nsample=cfg['atom']['nsample'],
            channels=atom_sa_ds_channels
        )
        
        ## FP layer (feature propagation back to atoms)
        atom_fp_in = cfg['atom']['sa'][-1] * 2 + cfg['atom']['linear'][-1]  # SA+DS + SA + Linear
        atom_fp_channels = [atom_fp_in] + cfg['atom']['fp']
        print('atom fp:', atom_fp_channels)
        self.atom_fp = FPModule(atom_fp_channels)
        
        ## Atom channels at each layer (for surface interpolation)
        self.atom_chs = [
            cfg['atom']['linear'][-1],  # 0: after linear
            cfg['atom']['sa'][-1],      # 1: after SA
            cfg['atom']['sa'][-1],      # 2: after SA+DS  
            cfg['atom']['fp'][-1]       # 3: after FP
        ]
        print('  -- atom channels:', self.atom_chs)
        print('-' * 50)
        
        # ========= Surface Head/SA/FP Module Initialization (Legacy Compatible) =========
        
        ## Point pooling layer
        self.point_pool = PointSampling(ratio=cfg['surf']['sampling'])
        
        ## Head layer (surface feature initialization)
        surf_in = surf_dims + self.atom_chs[cfg['surf']['head']['atom_id']]
        head_mlp = [surf_in] + cfg['surf']['head']['mlp']
        print('head', head_mlp, ' -- r:', cfg['surf']['radius'])
        
        # Build residual SA modules for head
        head_modules = []
        for i in range(len(head_mlp) - 1):
            channels = [head_mlp[i], head_mlp[i+1], head_mlp[i+1]]
            print('  -- head res:', i, channels)
            head_modules.append(SAModule_res(
                radius=cfg['surf']['radius'],
                nsample=cfg['surf']['nsample'],
                channels=channels
            ))
        self.surf_head = MultiInputSequential(*head_modules)
        self.surf_head_embd = Interp_Func(self.atom_chs[cfg['surf']['head']['atom_id']])
        
        ## SA layers (multiscale surface self-attention)
        self.surf_sa = nn.ModuleList()
        self.surf_sa_embd = nn.ModuleList()
        self.surf_cfp_fuse = nn.ModuleList()  # CFP fusion at each scale
        
        surf_out = head_mlp[-1]
        surf_ds_dims = [surf_out]  # Track dimensions for FP
        
        for i, sa_item in enumerate(cfg['surf']['sa']):
            surf_in = surf_out + self.atom_chs[sa_item['atom_id']]
            sa_mlp = [surf_in] + sa_item['mlp']
            sa_radius = cfg['surf']['radius'] * (2 ** (i + 1))
            print('sa', i, sa_mlp, ' -- r:', sa_radius)
            
            # Build residual SA modules
            sa_modules = []
            for j in range(len(sa_mlp) - 1):
                channels = [sa_mlp[j], sa_mlp[j+1], sa_mlp[j+1]]
                print('  -- sa res:', j, channels)
                sa_modules.append(SAModule_res(
                    radius=sa_radius,
                    nsample=cfg['surf']['nsample'],
                    channels=channels
                ))
            
            self.surf_sa.append(MultiInputSequential(*sa_modules))
            self.surf_sa_embd.append(Interp_Func(self.atom_chs[sa_item['atom_id']]))
            
            # Add CFP fusion for this scale
            self.surf_cfp_fuse.append(_CFPFuse(sa_mlp[-1], self.atom_chs[sa_item['atom_id']]))
            
            surf_out = sa_mlp[-1]
            surf_ds_dims.append(surf_out)
        
        ## FP layers (feature propagation decoder)
        self.surf_fp = nn.ModuleList()
        for i, fp_mlp in enumerate(cfg['surf']['fp']):
            surf_in = surf_out + surf_ds_dims[-(i+2)]
            surf_out = fp_mlp[-1]
            fp_channels = [surf_in] + fp_mlp
            self.surf_fp.append(FPModule(fp_channels))
            print('fp', i, fp_channels)
        
        # ========= Surface Classification Layer Initialization =========
        self.surf_fcn_embd = Interp_Func(self.atom_chs[cfg['fcn']['atom_id']])
        self.out_c = surf_out + self.atom_chs[cfg['fcn']['atom_id']]
        
        # ========= Chemical Feature Propagation Setup =========
        chem_cfg = cfg.get('chem', {})
        self.enable_kd = chem_cfg.get('enable_kd', True)
        self.enable_cfp = chem_cfg.get('enable_cfp', True)
        
        if self.enable_cfp:
            # Near and far atom queries for CFP
            self.query_near = AtomQuery(max(self.atom_chs), k=chem_cfg.get('k_near', 16))
            self.query_far = AtomQuery(max(self.atom_chs), k=chem_cfg.get('k_far', 8))
            print(f"CFP enabled: k_near={chem_cfg.get('k_near', 16)}, k_far={chem_cfg.get('k_far', 8)}")
        
        print(f"Final output channels: {self.out_c}")
        print('=' * 50)

    # -------------------------------------------------
    def _apply_cfp(self, geom_feats, geom_xyz, atom_feats_list, atom_xyz_list, fuse_block, atom_id):
        """Apply CFP fusion with near/far atom queries."""
        if not self.enable_cfp:
            return geom_feats
            
        atom_feats = atom_feats_list[atom_id]
        atom_xyz = atom_xyz_list[atom_id]
        
        # Near and far queries
        near = self.query_near(atom_feats, atom_xyz, geom_xyz)
        far = self.query_far(atom_feats, atom_xyz_list[0], geom_xyz)  # Use original atom coords for far
        
        return fuse_block(geom_feats, near, far)

    # -------------------------------------------------
    def forward(self, pdb: dict):
        """Forward pass matching legacy implementation exactly."""
        
        # Unpack input data (matching legacy format)
        atom_xyz = pdb['atom']['xyz'].unsqueeze(0).contiguous()                           # 1, N, 3
        atom_types = pdb['atom']['types'].unsqueeze(0).transpose(1, 2).contiguous()       # 1, 6, N
        res_xyz = pdb['residue']['xyz'].unsqueeze(0).contiguous()                         # 1, N', 3
        surf_xyz = pdb['surface']['xyz'].unsqueeze(0).contiguous()                        # 1, M, 3
        surf_curvs = pdb['surface']['curvatures'].unsqueeze(0).transpose(1, 2).contiguous() # 1, 10, M
        
        # ========== Atom Feature Embedding (Full Legacy Hierarchy) ==========
        atom_feats_list = []
        atom_xyz_list = [atom_xyz, atom_xyz, res_xyz, atom_xyz]  # Coordinates for each layer
        
        # Linear layer
        atom_feats = self.atom_linear(atom_types)
        atom_feats_list.append(atom_feats)
        
        # SA layer
        atom_feats, _ = self.atom_sa(atom_feats, atom_xyz)
        atom_feats_list.append(atom_feats)
        
        # SA+DS layer (downsample to residues)
        atom_feats, _ = self.atom_sa_ds(atom_feats, atom_xyz, res_xyz)
        atom_feats_list.append(atom_feats)
        
        # FP layer (upsample back to atoms)
        atom_feats = self.atom_fp(
            atom_xyz,
            res_xyz,
            torch.cat(atom_feats_list[:2], dim=1),  # Concat linear + SA features
            atom_feats
        )
        atom_feats_list.append(atom_feats)
        
        # ========== Surface Feature Learning (Full Legacy Pipeline) ==========
        surf_xyz_list = [surf_xyz]
        surf_feats_list = []
        
        # Head layer
        atom_feats = atom_feats_list[self.cfg['surf']['head']['atom_id']]
        atom_xyz_curr = atom_xyz_list[self.cfg['surf']['head']['atom_id']]
        atom_feats_interp = self.surf_head_embd(atom_feats, atom_xyz_curr, surf_xyz_list[0])
        
        surf_feats = torch.cat([surf_curvs, atom_feats_interp], dim=1)
        surf_feats, _ = self.surf_head(surf_feats, surf_xyz_list[0])
        surf_feats_list.append(surf_feats)
        
        # SA layers (multiscale with CFP)
        for i in range(len(self.surf_sa)):
            atom_feats = atom_feats_list[self.cfg['surf']['sa'][i]['atom_id']]
            atom_xyz_curr = atom_xyz_list[self.cfg['surf']['sa'][i]['atom_id']]
            
            # Point pooling/sampling
            surf_feats = surf_feats_list[i]
            surf_feats, surf_xyz = self.point_pool(surf_feats, surf_xyz_list[i])
            
            # Atom interpolation
            atom_feats_interp = self.surf_sa_embd[i](atom_feats, atom_xyz_curr, surf_xyz)
            surf_feats = torch.cat([surf_feats, atom_feats_interp], dim=1)
            
            # SA operation
            surf_feats, _ = self.surf_sa[i](surf_feats, surf_xyz)
            
            # Apply CFP fusion if enabled
            if self.enable_cfp:
                surf_feats = self._apply_cfp(
                    surf_feats, surf_xyz, atom_feats_list, atom_xyz_list,
                    self.surf_cfp_fuse[i], self.cfg['surf']['sa'][i]['atom_id']
                )
            
            surf_xyz_list.append(surf_xyz)
            surf_feats_list.append(surf_feats)
        
        # FP layers (decoder with skip connections)
        for i in range(len(self.surf_fp)):
            surf_feats = self.surf_fp[i](
                surf_xyz_list[-(i+2)],  # Target coordinates
                surf_xyz_list[-(i+1)],  # Source coordinates
                surf_feats_list[-(i+2)], # Target features (skip connection)
                surf_feats              # Source features
            )
        
        # ========== Final FCN Layer ==========
        atom_feats = atom_feats_list[self.cfg['fcn']['atom_id']]
        atom_xyz_curr = atom_xyz_list[self.cfg['fcn']['atom_id']]
        atom_feats_final = self.surf_fcn_embd(atom_feats, atom_xyz_curr, surf_xyz_list[0])
        
        surf_feats = torch.cat([surf_feats, atom_feats_final], dim=1)
        
        return surf_feats
