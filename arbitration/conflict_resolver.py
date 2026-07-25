from arbitration.priority import PriorityTier

class ConflictResolver:
    def __init__(self, compatibility_map=None):
        """
        Resolves conflicts between multiple overlapping corridor requests at an RSU.
        
        - compatibility_map: Dict mapping directions to compatible directions.
                             If None, defaults to standard N-S and E-W compatibility.
        """
        if compatibility_map is None:
            # Standard intersection directional compatibility
            self.compatibility_map = {
                "N": {"N", "S"},
                "S": {"N", "S"},
                "E": {"E", "W"},
                "W": {"E", "W"},
            }
        else:
            self.compatibility_map = compatibility_map

    def are_compatible(self, req1, req2):
        """
        Determines if two requests can be served simultaneously.
        
        They are compatible if:
        1. They do not share any road segments/junctions in their routes (no spatial overlap).
        2. OR they share road segments/junctions but their approach directions are compatible
           (e.g., both going North, or one North and one South).
        """
        # 1. Spatial overlap check
        shared_elements = set(req1.route).intersection(set(req2.route))
        if not shared_elements:
            # No spatial overlap -> compatible (can serve both)
            return True
            
        # 2. Direction compatibility check
        dir1 = req1.direction
        dir2 = req2.direction
        
        if dir1 == dir2:
            # Same direction -> merge into one green wave
            return True
            
        # Check compatibility map
        compat_dirs = self.compatibility_map.get(dir1, {dir1})
        return dir2 in compat_dirs

    def resolve(self, active_requests, aging_scheduler):
        """
        Resolves conflicts among active requests using a greedy selection algorithm:
        1. Sort all requests using the aging scheduler (highest priority score first).
        2. Maintain a list of "granted" requests and "delayed" requests.
        3. For each request in sorted order:
           - Check if it is compatible with all requests currently in the "granted" list.
           - If compatible, add to "granted" (grant corridor).
           - If conflicting, add to "delayed" (wait and age).
           
        Returns: Tuple of (granted_list, delayed_list)
        """
        sorted_reqs = aging_scheduler.get_sorted_requests(active_requests)
        
        granted = []
        delayed = []
        
        for req in sorted_reqs:
            # Check compatibility against all already granted requests
            is_compatible = True
            for g_req in granted:
                if not self.are_compatible(req, g_req):
                    is_compatible = False
                    break
                    
            if is_compatible:
                granted.append(req)
            else:
                delayed.append(req)
                
        return granted, delayed
