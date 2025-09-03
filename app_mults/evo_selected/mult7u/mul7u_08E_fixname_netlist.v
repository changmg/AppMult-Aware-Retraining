/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:14:18 2025
/////////////////////////////////////////////////////////////


module mult_7x7_seq ( clk, in, w, out );
  input [6:0] in;
  input [6:0] w;
  output [13:0] out;
  input clk;
  wire   n96, n97, n98, n99, n100, n101, n102, n103, n104, n105, n106, n107,
         n108, n109, n110, n111, n112, n113, n114, n115, n116, n117, n118,
         n119, n120, n121, n122, n123, n124, n125, n126, n127, n128, n129,
         n130, n131, n132, n133, n134, n135, n136, n137, n138, n139, n140,
         n141, n142, n143, n144, n145, n146, n147, n148, n149, n150, n151,
         n152, n153, n154, n155, n156, n157, n158, n159, n160, n161, n162,
         n163, n164, n165, n166, n167, n168, n169, n170, n171, n172, n173,
         n174, n175, n176, n177, n178, n179, n180, n181, n182, n183, n184,
         n185, n186, n187, n188, n189, n190, n191, n192, n193, n194, n195,
         n196, n197, n198, n199, n200, n201, n202, n203, n204, n205, n206,
         n207, n208, n209, n210, n211, n212, n213, n214, n215, n216, n217,
         n218, n219;
  wire   [6:0] in_reg;
  wire   [6:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n117), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n116), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n115), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n114), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n113), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n112), .CLK(clk), .QN(in_reg[0])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n110), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n109), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n108), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n107), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n106), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n105), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n104), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n103), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n121), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n119), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n102), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n101), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n100), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n99), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n98), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n122), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n123), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n97), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n120), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n96), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n118), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n111), .CLK(clk), .QN(w_reg[6]) );
  OAI21xp33_ASAP7_75t_R U126 ( .A1(n143), .A2(n142), .B(n120), .Y(n144) );
  OAI21xp33_ASAP7_75t_R U127 ( .A1(n139), .A2(n129), .B(n141), .Y(n128) );
  OAI21xp33_ASAP7_75t_R U128 ( .A1(n195), .A2(n194), .B(n193), .Y(n196) );
  AOI22xp33_ASAP7_75t_R U129 ( .A1(in_reg[5]), .A2(w_reg[4]), .B1(w_reg[3]), 
        .B2(in_reg[6]), .Y(n140) );
  OAI21xp33_ASAP7_75t_R U130 ( .A1(n133), .A2(n127), .B(n126), .Y(n219) );
  AOI22xp33_ASAP7_75t_R U131 ( .A1(in_reg[1]), .A2(w_reg[6]), .B1(n133), .B2(
        n127), .Y(n126) );
  AOI22xp33_ASAP7_75t_R U132 ( .A1(in_reg[5]), .A2(w_reg[2]), .B1(in_reg[6]), 
        .B2(w_reg[1]), .Y(n99) );
  OAI21xp33_ASAP7_75t_R U133 ( .A1(n165), .A2(n164), .B(n181), .Y(n102) );
  OAI21xp33_ASAP7_75t_R U134 ( .A1(n184), .A2(n183), .B(n200), .Y(n119) );
  INVxp33_ASAP7_75t_R U135 ( .A(w[6]), .Y(n111) );
  INVxp33_ASAP7_75t_R U136 ( .A(in[6]), .Y(n118) );
  INVxp33_ASAP7_75t_R U137 ( .A(in[4]), .Y(n116) );
  INVxp33_ASAP7_75t_R U138 ( .A(in[5]), .Y(n117) );
  INVxp33_ASAP7_75t_R U139 ( .A(in[0]), .Y(n112) );
  INVxp33_ASAP7_75t_R U140 ( .A(w[5]), .Y(n110) );
  INVxp33_ASAP7_75t_R U141 ( .A(in[3]), .Y(n115) );
  INVxp33_ASAP7_75t_R U142 ( .A(w[3]), .Y(n108) );
  INVxp33_ASAP7_75t_R U143 ( .A(w[2]), .Y(n107) );
  INVxp33_ASAP7_75t_R U144 ( .A(in[2]), .Y(n114) );
  INVxp33_ASAP7_75t_R U145 ( .A(in[1]), .Y(n113) );
  INVxp33_ASAP7_75t_R U146 ( .A(w[1]), .Y(n106) );
  INVxp33_ASAP7_75t_R U147 ( .A(w[4]), .Y(n109) );
  INVxp33_ASAP7_75t_R U148 ( .A(w[0]), .Y(n105) );
  NAND2xp33_ASAP7_75t_R U149 ( .A(in_reg[5]), .B(w_reg[3]), .Y(n97) );
  NAND2xp33_ASAP7_75t_R U150 ( .A(w_reg[5]), .B(in_reg[2]), .Y(n133) );
  INVxp33_ASAP7_75t_R U151 ( .A(n99), .Y(n125) );
  NAND3xp33_ASAP7_75t_R U152 ( .A(w_reg[5]), .B(in_reg[0]), .C(n125), .Y(n124)
         );
  A2O1A1Ixp33_ASAP7_75t_R U153 ( .A1(w_reg[5]), .A2(in_reg[0]), .B(n125), .C(
        n124), .Y(n127) );
  NAND2xp33_ASAP7_75t_R U154 ( .A(in_reg[2]), .B(w_reg[0]), .Y(n218) );
  NOR2xp33_ASAP7_75t_R U155 ( .A(n219), .B(n218), .Y(n217) );
  NAND2xp33_ASAP7_75t_R U156 ( .A(w_reg[6]), .B(in_reg[1]), .Y(n137) );
  AND4x1_ASAP7_75t_R U157 ( .A(in_reg[5]), .B(in_reg[6]), .C(w_reg[2]), .D(
        w_reg[1]), .Y(n139) );
  INVxp33_ASAP7_75t_R U158 ( .A(n97), .Y(n141) );
  NAND2xp33_ASAP7_75t_R U159 ( .A(in_reg[6]), .B(w_reg[2]), .Y(n129) );
  OAI31xp33_ASAP7_75t_R U160 ( .A1(n139), .A2(n141), .A3(n129), .B(n128), .Y(
        n146) );
  NAND2xp33_ASAP7_75t_R U161 ( .A(w_reg[4]), .B(in_reg[3]), .Y(n130) );
  HAxp5_ASAP7_75t_R U162 ( .A(n146), .B(n130), .SN(n131) );
  NAND3xp33_ASAP7_75t_R U163 ( .A(w_reg[3]), .B(in_reg[4]), .C(n131), .Y(n147)
         );
  A2O1A1Ixp33_ASAP7_75t_R U164 ( .A1(in_reg[4]), .A2(w_reg[3]), .B(n131), .C(
        n147), .Y(n149) );
  NAND3xp33_ASAP7_75t_R U165 ( .A(n149), .B(w_reg[5]), .C(in_reg[3]), .Y(n132)
         );
  A2O1A1Ixp33_ASAP7_75t_R U166 ( .A1(in_reg[3]), .A2(w_reg[5]), .B(n149), .C(
        n132), .Y(n152) );
  NAND2xp33_ASAP7_75t_R U167 ( .A(w_reg[5]), .B(in_reg[0]), .Y(n134) );
  MAJIxp5_ASAP7_75t_R U168 ( .A(n99), .B(n134), .C(n133), .Y(n151) );
  XOR2xp5_ASAP7_75t_R U169 ( .A(n152), .B(n151), .Y(n156) );
  NAND2xp33_ASAP7_75t_R U170 ( .A(w_reg[6]), .B(in_reg[2]), .Y(n135) );
  HAxp5_ASAP7_75t_R U171 ( .A(n156), .B(n135), .SN(n157) );
  NAND2xp33_ASAP7_75t_R U172 ( .A(w_reg[4]), .B(in_reg[4]), .Y(n136) );
  HAxp5_ASAP7_75t_R U173 ( .A(n157), .B(n136), .SN(n161) );
  HAxp5_ASAP7_75t_R U174 ( .A(n137), .B(n161), .SN(n138) );
  NAND2xp33_ASAP7_75t_R U175 ( .A(n217), .B(n138), .Y(n162) );
  OAI21xp33_ASAP7_75t_R U176 ( .A1(n217), .A2(n138), .B(n162), .Y(n101) );
  AOI31xp33_ASAP7_75t_R U177 ( .A1(in_reg[6]), .A2(n141), .A3(w_reg[2]), .B(
        n139), .Y(n98) );
  AOI31xp33_ASAP7_75t_R U178 ( .A1(in_reg[6]), .A2(n141), .A3(w_reg[4]), .B(
        n140), .Y(n143) );
  INVxp33_ASAP7_75t_R U179 ( .A(n98), .Y(n142) );
  NAND2xp33_ASAP7_75t_R U180 ( .A(n143), .B(n142), .Y(n120) );
  INVxp33_ASAP7_75t_R U181 ( .A(in_reg[4]), .Y(n168) );
  INVxp33_ASAP7_75t_R U182 ( .A(w_reg[5]), .Y(n145) );
  NOR3xp33_ASAP7_75t_R U183 ( .A(n145), .B(n168), .C(n144), .Y(n173) );
  O2A1O1Ixp33_ASAP7_75t_R U184 ( .A1(n168), .A2(n145), .B(n144), .C(n173), .Y(
        n170) );
  NAND3xp33_ASAP7_75t_R U185 ( .A(w_reg[4]), .B(in_reg[3]), .C(n146), .Y(n148)
         );
  NAND2xp33_ASAP7_75t_R U186 ( .A(n148), .B(n147), .Y(n171) );
  XOR2xp5_ASAP7_75t_R U187 ( .A(n170), .B(n171), .Y(n155) );
  NAND3xp33_ASAP7_75t_R U188 ( .A(w_reg[6]), .B(in_reg[3]), .C(n155), .Y(n122)
         );
  INVxp33_ASAP7_75t_R U189 ( .A(n149), .Y(n150) );
  NAND3xp33_ASAP7_75t_R U190 ( .A(w_reg[5]), .B(in_reg[3]), .C(n150), .Y(n154)
         );
  NAND2xp33_ASAP7_75t_R U191 ( .A(n152), .B(n151), .Y(n153) );
  NAND2xp33_ASAP7_75t_R U192 ( .A(n154), .B(n153), .Y(n175) );
  A2O1A1Ixp33_ASAP7_75t_R U193 ( .A1(in_reg[3]), .A2(w_reg[6]), .B(n155), .C(
        n122), .Y(n174) );
  HAxp5_ASAP7_75t_R U194 ( .A(n175), .B(n174), .SN(n180) );
  INVxp33_ASAP7_75t_R U195 ( .A(n180), .Y(n160) );
  NAND3xp33_ASAP7_75t_R U196 ( .A(w_reg[6]), .B(in_reg[2]), .C(n156), .Y(n159)
         );
  NAND3xp33_ASAP7_75t_R U197 ( .A(w_reg[4]), .B(in_reg[4]), .C(n157), .Y(n158)
         );
  NAND2xp33_ASAP7_75t_R U198 ( .A(n159), .B(n158), .Y(n179) );
  HAxp5_ASAP7_75t_R U199 ( .A(n160), .B(n179), .SN(n165) );
  NAND3xp33_ASAP7_75t_R U200 ( .A(w_reg[6]), .B(in_reg[1]), .C(n161), .Y(n163)
         );
  NAND2xp33_ASAP7_75t_R U201 ( .A(n163), .B(n162), .Y(n164) );
  NAND2xp33_ASAP7_75t_R U202 ( .A(n165), .B(n164), .Y(n181) );
  NAND2xp33_ASAP7_75t_R U203 ( .A(in_reg[6]), .B(w_reg[4]), .Y(n166) );
  OA21x2_ASAP7_75t_R U204 ( .A1(n166), .A2(n97), .B(n120), .Y(n195) );
  AND2x2_ASAP7_75t_R U205 ( .A(in_reg[5]), .B(w_reg[5]), .Y(n188) );
  NAND4xp25_ASAP7_75t_R U206 ( .A(in_reg[5]), .B(in_reg[6]), .C(w_reg[4]), .D(
        w_reg[5]), .Y(n193) );
  A2O1A1Ixp33_ASAP7_75t_R U207 ( .A1(w_reg[4]), .A2(in_reg[6]), .B(n188), .C(
        n193), .Y(n194) );
  HAxp5_ASAP7_75t_R U208 ( .A(n195), .B(n194), .SN(n96) );
  INVxp33_ASAP7_75t_R U209 ( .A(w_reg[6]), .Y(n206) );
  NAND2xp33_ASAP7_75t_R U210 ( .A(w_reg[6]), .B(in_reg[4]), .Y(n167) );
  NOR2xp33_ASAP7_75t_R U211 ( .A(n96), .B(n167), .Y(n192) );
  O2A1O1Ixp33_ASAP7_75t_R U212 ( .A1(n206), .A2(n168), .B(n96), .C(n192), .Y(
        n169) );
  INVxp33_ASAP7_75t_R U213 ( .A(n169), .Y(n189) );
  AND2x2_ASAP7_75t_R U214 ( .A(n171), .B(n170), .Y(n172) );
  NOR2xp33_ASAP7_75t_R U215 ( .A(n173), .B(n172), .Y(n190) );
  XOR2xp5_ASAP7_75t_R U216 ( .A(n189), .B(n190), .Y(n199) );
  INVxp33_ASAP7_75t_R U217 ( .A(n199), .Y(n178) );
  INVxp33_ASAP7_75t_R U218 ( .A(n174), .Y(n176) );
  NAND2xp33_ASAP7_75t_R U219 ( .A(n176), .B(n175), .Y(n177) );
  NAND2xp33_ASAP7_75t_R U220 ( .A(n122), .B(n177), .Y(n198) );
  HAxp5_ASAP7_75t_R U221 ( .A(n178), .B(n198), .SN(n184) );
  NAND2xp33_ASAP7_75t_R U222 ( .A(n180), .B(n179), .Y(n182) );
  NAND2xp33_ASAP7_75t_R U223 ( .A(n182), .B(n181), .Y(n183) );
  NAND2xp33_ASAP7_75t_R U224 ( .A(n184), .B(n183), .Y(n200) );
  NAND3xp33_ASAP7_75t_R U225 ( .A(in_reg[6]), .B(n188), .C(w_reg[6]), .Y(n123)
         );
  AND2x2_ASAP7_75t_R U226 ( .A(in_reg[6]), .B(w_reg[5]), .Y(n185) );
  A2O1A1Ixp33_ASAP7_75t_R U227 ( .A1(w_reg[6]), .A2(in_reg[5]), .B(n185), .C(
        n123), .Y(n197) );
  O2A1O1Ixp33_ASAP7_75t_R U228 ( .A1(n195), .A2(n194), .B(n193), .C(n197), .Y(
        n205) );
  NAND2xp33_ASAP7_75t_R U229 ( .A(in_reg[6]), .B(w_reg[6]), .Y(n187) );
  NAND2xp33_ASAP7_75t_R U230 ( .A(n205), .B(n187), .Y(n186) );
  OAI31xp33_ASAP7_75t_R U231 ( .A1(n205), .A2(n188), .A3(n187), .B(n186), .Y(
        n215) );
  NOR2xp33_ASAP7_75t_R U232 ( .A(n190), .B(n189), .Y(n191) );
  NOR2xp33_ASAP7_75t_R U233 ( .A(n192), .B(n191), .Y(n203) );
  XOR2xp5_ASAP7_75t_R U234 ( .A(n197), .B(n196), .Y(n202) );
  NAND2xp33_ASAP7_75t_R U235 ( .A(n203), .B(n202), .Y(n213) );
  NAND2xp33_ASAP7_75t_R U236 ( .A(n199), .B(n198), .Y(n201) );
  NAND2xp33_ASAP7_75t_R U237 ( .A(n201), .B(n200), .Y(n212) );
  NOR2xp33_ASAP7_75t_R U238 ( .A(n203), .B(n202), .Y(n211) );
  INVxp33_ASAP7_75t_R U239 ( .A(n123), .Y(n204) );
  AOI211xp5_ASAP7_75t_R U240 ( .A1(in_reg[6]), .A2(n211), .B(n205), .C(n204), 
        .Y(n207) );
  NOR2xp33_ASAP7_75t_R U241 ( .A(n207), .B(n206), .Y(n208) );
  AOI31xp33_ASAP7_75t_R U242 ( .A1(n215), .A2(n213), .A3(n212), .B(n208), .Y(
        n104) );
  INVxp33_ASAP7_75t_R U243 ( .A(n211), .Y(n210) );
  NAND3xp33_ASAP7_75t_R U244 ( .A(n212), .B(n213), .C(n210), .Y(n209) );
  A2O1A1Ixp33_ASAP7_75t_R U245 ( .A1(n213), .A2(n210), .B(n212), .C(n209), .Y(
        n121) );
  AO21x1_ASAP7_75t_R U246 ( .A1(n213), .A2(n212), .B(n211), .Y(n216) );
  NAND2xp33_ASAP7_75t_R U247 ( .A(n215), .B(n216), .Y(n214) );
  OAI21xp33_ASAP7_75t_R U248 ( .A1(n216), .A2(n215), .B(n214), .Y(n103) );
  AO21x1_ASAP7_75t_R U249 ( .A1(n219), .A2(n218), .B(n217), .Y(n100) );
endmodule

